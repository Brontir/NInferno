#include "bench.h"
template<class L,class R> void bench_restore(const char* tag, int width,int batch,int heads,int arg,int kind,int repeats,L launch,R restore){
    CK(cudaDeviceSynchronize());
    for(int i=0;i<4;i++){launch(false);launch(true);}CK(cudaGetLastError());CK(cudaStreamSynchronize(s));
    cudaGraphExec_t graphs[2];
    for(int a=0;a<2;a++){
        CK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        for(int i=0;i<repeats;i++)launch(a);
        cudaGraph_t g;CK(cudaStreamEndCapture(s,&g));CK(cudaGraphInstantiate(graphs+a,g,0));CK(cudaGraphDestroy(g));
    }
    cudaEvent_t t[2];CK(cudaEventCreate(&t[0]));CK(cudaEventCreate(&t[1]));
    for(int a=0;a<2;a++)CK(cudaGraphLaunch(graphs[a],s));
    CK(cudaStreamSynchronize(s));
    for(int j=0;j<samples;j++){
        bool flip=order_rng()&1;
        double timing[2][2];int count[2]={};
        for(int i=0;i<4;i++){
            int arm=(i==0||i==3)?flip:!flip;
            restore();
            CK(cudaEventRecord(t[0],s));CK(cudaGraphLaunch(graphs[arm],s));CK(cudaEventRecord(t[1],s));
            CK(cudaEventSynchronize(t[1]));float ms;CK(cudaEventElapsedTime(&ms,t[0],t[1]));
            timing[arm][count[arm]++]=ms*1000./repeats;
        }
        printf("%s,%u,%d,%d,%d,%d,%d,%d,%d,%d,%.7f,%.7f,%.7f,%.7f\n",
               tag,seed,width,batch,heads,arg,kind,repeats,j,int(flip),
               timing[0][0],timing[0][1],timing[1][0],timing[1][1]);
    }
    for(int a=0;a<2;a++){CK(cudaGraphExecDestroy(graphs[a]));CK(cudaEventDestroy(t[a]));}
    fflush(stdout);
}
namespace ik {
struct Inkling2ConvState {
    void* data                    = nullptr; // BF16
    std::int64_t stride           = 0;       // values between the rows of two positions, >= C
    std::int32_t rows             = 0;       // positions the ring holds: a power of two, >= 4
    std::int64_t slot_stride      = 0;       // values between two slots' planes
    const std::int32_t* slots     = nullptr;
    const std::int32_t* positions = nullptr; // device I32 [T, B]; read at column 0
    const std::int32_t* stored    = nullptr; // device I32 [B], with T + 3 <= rows; null: all T

    // The same ring's channels from `channel` on.
    [[nodiscard]] Inkling2ConvState from(std::int64_t channel) const noexcept {
        Inkling2ConvState out = *this;
        out.data              = static_cast<unsigned char*>(data) + channel * 2;
        return out;
    }
};

// The fewest rows a ring takes for calls that write each of `columns` columns.
[[nodiscard]] constexpr std::int32_t inkling2_conv_rows(std::int32_t columns) noexcept {
    std::int32_t rows = 4;
    while (rows < columns + 3) { rows *= 2; }
    return rows;
}

__device__ __forceinline__ float bf(const __nv_bfloat16* p, std::int64_t i) {
    return __bfloat162float(p[i]);
}
constexpr int kConvThreads = 256;

int conv_threads(bool dynamic, int tokens) {
    return !dynamic && tokens > 1 && tokens < 8 ? 128 : kConvThreads;
}

// With two to seven static columns, read every input before the first
// in-place store. One column keeps the original launch.
template <class Launch>
void launch_static_conv(int tokens, const Launch& launch) {
    if (tokens == 1)
        launch.template operator()<1>();
    else if (tokens <= 4)
        launch.template operator()<4>();
    else if (tokens < 8)
        launch.template operator()<7>();
    else
        launch.template operator()<8>();
}

// One batch row's ring of inputs (Inkling2ConvState), a channel at a time.
struct ConvRing {
    __nv_bfloat16* plane;
    std::int64_t stride;
    int mask, base, stored;
    bool whole; // the call writes each of its columns, else its last three

    __device__ __forceinline__ ConvRing(const Inkling2ConvState& st, int b, int tokens)
        : plane(static_cast<__nv_bfloat16*>(st.data) +
                (st.slots ? st.slots[b] : b) * st.slot_stride),
          stride(st.stride), mask(st.rows - 1),
          base(st.positions[static_cast<std::int64_t>(b) * tokens]),
          stored(st.stored ? st.stored[b] : tokens), whole(tokens + 3 <= st.rows) {}

    // The place of channel c's input `t` columns into the call (t < 0: before it).
    __device__ __forceinline__ __nv_bfloat16& at(int t, int c) const {
        return plane[((base + t) & mask) * stride + c];
    }

    __device__ __forceinline__ float read(int t, int c) const { return __bfloat162float(at(t, c)); }

    __device__ __forceinline__ void write(int t, int c, float x) const {
        at(t, c) = __float2bfloat16(x);
    }
};

template <int kStep, bool Dynamic, bool Add = false, bool Tile = false>
__device__ __forceinline__ void
apply_conv(const __nv_bfloat16* x, const float* w, const __nv_bfloat16* taps, int heads,
           Inkling2ConvState st, __nv_bfloat16* out, int channels, int tokens, float scale,
           const __nv_bfloat16* residual, float* filtered = nullptr, int kv_head = 0,
           int sequence = 0) {
    const int block = filtered ? kv_head : int(blockIdx.x);
    const int c = block * blockDim.x + threadIdx.x, b = filtered ? sequence : int(blockIdx.y);
    if (c >= channels) { return; }
    const int head = Dynamic ? c / (channels / heads) : 0;
    const ConvRing ring(st, b, tokens);
    x += static_cast<std::int64_t>(b) * tokens * channels;
    out += static_cast<std::int64_t>(b) * tokens * channels;
    if constexpr (Add) residual += static_cast<std::int64_t>(b) * tokens * channels;
    if constexpr (Dynamic) { taps += static_cast<std::int64_t>(b) * tokens * heads * 4; }
    const int first = Tile ? int(blockIdx.z) * kStep : 0;
    float u0, u1, u2;
    if (first == 0) {
        u0 = ring.read(-3, c);
        u1 = ring.read(-2, c);
        u2 = ring.read(-1, c);
    } else {
        u0 = bf(x, std::int64_t(first - 3) * channels + c);
        u1 = bf(x, std::int64_t(first - 2) * channels + c);
        u2 = bf(x, std::int64_t(first - 1) * channels + c);
    }
    const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    // A channel owns its history for the entire sequence. Bring the raw inputs in
    // together before any in-place stores, then advance the history in token order.
    for (int start = first; start < tokens;) {
        float raw[kStep], coeff[kStep][4], skip[kStep];
#pragma unroll
        for (int j = 0; j < kStep; ++j) {
            if (start + j < tokens) {
                if constexpr (Add) skip[j] = bf(residual, std::int64_t(start + j) * channels + c);
                raw[j] = bf(x, static_cast<std::int64_t>(start + j) * channels + c);
                if constexpr (Dynamic) {
                    const std::int64_t tb =
                        (static_cast<std::int64_t>(start + j) * heads + head) * 4;
#pragma unroll
                    for (int lag = 0; lag < 4; ++lag) coeff[j][lag] = bf(taps, tb + lag);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < kStep; ++j) {
            const int t = start + j;
            if (t >= tokens) { break; }
            const std::int64_t i = static_cast<std::int64_t>(t) * channels + c;
            const float xt       = raw[j];
            float y              = xt + w0 * u0 + w1 * u1 + w2 * u2 + w3 * xt;
            if constexpr (Dynamic) {
                // lag 0 reads u[t], lag 1 u[t-1], lag 2 u[t-2], lag 3 u[t-3]
                y += coeff[j][0] * xt + coeff[j][1] * u2 + coeff[j][2] * u1 + coeff[j][3] * u0;
            }
            const auto v = __float2bfloat16(y * scale);
            if constexpr (Add) {
                out[i] = __float2bfloat16(skip[j] + __bfloat162float(v));
            } else if (filtered) {
                // A short K/V head is consumed by this block after the BF16 boundary.
                filtered[(t - first) * 128 + threadIdx.x] = __bfloat162float(v);
            } else {
                out[i] = v;
            }
            if (ring.whole && t < ring.stored) { ring.write(t, c, xt); }
            u0 = u1;
            u1 = u2;
            u2 = xt;
        }
        // launch_static_conv covers the entire short sequence. Dynamic taps
        // still advance one step at a time, and long calls use steps of eight.
        if (Tile || filtered || kStep == 4 || kStep == 7 || tokens - start <= kStep) { break; }
        start += kStep;
    }
    if (ring.whole) { return; }
    if constexpr (Tile) {
        // Tile zero alone reads the ring and writes the last inputs to it. Later tiles read the
        // three preceding inputs from the disjoint, immutable source.
        if (first != 0) return;
        u0 = bf(x, std::int64_t(tokens - 3) * channels + c);
        u1 = bf(x, std::int64_t(tokens - 2) * channels + c);
        u2 = bf(x, std::int64_t(tokens - 1) * channels + c);
    }
    ring.write(tokens - 3, c, u0);
    ring.write(tokens - 2, c, u1);
    ring.write(tokens - 1, c, u2);
}

template <int kStep, bool Dynamic, bool Add = false, bool Tile = false>
__global__ void conv_kernel(const __nv_bfloat16* x, const float* w, const __nv_bfloat16* taps,
                            int heads, Inkling2ConvState st, __nv_bfloat16* out, int channels,
                            int tokens, float scale, const __nv_bfloat16* residual) {
    apply_conv<kStep, Dynamic, Add, Tile>(x, w, taps, heads, st, out, channels, tokens, scale,
                                          residual);
}

// Eight warps filter 32 tokens in place, four consecutive samples per lane.
__global__ void conv_frame_kernel(__nv_bfloat16* data, const float* w, Inkling2ConvState st,
                                  int channels, int tokens, float scale) {
    constexpr int Cols = 32, Team = 8, Step = 4, strip = Team * Step;
    const int b = blockIdx.y, t = threadIdx.x / Cols, lane = threadIdx.x % Cols;
    const int c = blockIdx.x * Cols + lane;
    const ConvRing ring(st, b, tokens);
    const auto offset = std::int64_t(b) * tokens * channels + c;
    const float w0 = w[4 * c], w1 = w[4 * c + 1], w2 = w[4 * c + 2], w3 = w[4 * c + 3];
    // Exchange the tail of each time group, keeping all other values local.
    __shared__ float edge[3 * (Team + 1)][Cols];
    if (t < 3) edge[t][lane] = ring.read(t - 3, c);
    for (int start = 0;; start += strip) {
        const int row = start + t * Step;
        float x[Step];
#pragma unroll
        for (int i = 0; i < Step; i++) {
            const int pos = row + i;
            x[i]          = pos < tokens ? bf(data, offset + std::int64_t(pos) * channels) : 0.f;
            if (i > 0) edge[3 * t + 2 + i][lane] = x[i];
        }
        __syncthreads();
        float u0 = edge[3 * t][lane], u1 = edge[3 * t + 1][lane], u2 = edge[3 * t + 2][lane];
#pragma unroll
        for (int i = 0; i < Step; ++i) {
            const int pos = row + i;
            if (pos >= tokens) break;
            const float v                               = x[i];
            const float y                               = v + w0 * u0 + w1 * u1 + w2 * u2 + w3 * v;
            data[offset + std::int64_t(pos) * channels] = __float2bfloat16(y * scale);
            if (ring.whole ? pos < ring.stored : pos >= tokens - 3) ring.write(pos, c, v);
            u0 = u1;
            u1 = u2;
            u2 = v;
        }
        if (tokens - start <= strip) break;
        const float carry = t < 3 ? edge[3 * Team + t][lane] : 0.f;
        __syncthreads();
        if (t < 3) edge[t][lane] = carry;
    }
}

template<int Step,int Vec>
__global__ void conv_packet(const __nv_bfloat16* x,const float* w,Inkling2ConvState st,__nv_bfloat16* out,int channels,int tokens,float scale){
    using V=std::conditional_t<Vec==8,uint4,std::conditional_t<Vec==4,uint2,unsigned>>;
    union Pack { V bits; __nv_bfloat16 data[Vec]; };
    const int c=Vec*(int(blockIdx.x)*int(blockDim.x)+threadIdx.x);
    if(c>=channels)return;
    const int b=blockIdx.y,first=int(blockIdx.z)*Step;
    const auto offset=std::int64_t(b)*tokens*channels+c;
    x+=offset;out+=offset;
    const ConvRing ring(st,b,tokens);
    Pack p[Step+3],y[Step];
#pragma unroll
    for(int j=0;j<Step+3;j++){
       const int pos=first+j-3;
       if(pos>=0&&pos<tokens)p[j].bits=*reinterpret_cast<const V*>(x+std::int64_t(pos)*channels);
       else if(pos<0) {
#pragma unroll
          for(int i=0;i<Vec;i++)p[j].data[i]=ring.at(pos,c+i);
       }else p[j].bits=V{};
    }
#pragma unroll
    for(int i=0;i<Vec;i++){
        const auto weights=*reinterpret_cast<const float4*>(w+4*(c+i));
        float a=__bfloat162float(p[0].data[i]),b1=__bfloat162float(p[1].data[i]),d=__bfloat162float(p[2].data[i]);
#pragma unroll
        for(int j=0;j<Step;j++){
            float v=__bfloat162float(p[j+3].data[i]);
            float val=v+weights.x*a+weights.y*b1+weights.z*d+weights.w*v;
            y[j].data[i]=__float2bfloat16(val*scale);
            a=b1;b1=d;d=v;
        }
    }
#pragma unroll
    for(int j=0;j<Step;j++){
       const int pos=first+j;
       if(pos<tokens){
           *reinterpret_cast<V*>(out+std::int64_t(pos)*channels)=y[j].bits;
           if(ring.whole&&pos<ring.stored){
#pragma unroll
             for(int i=0;i<Vec;i++)ring.at(pos,c+i)=p[j+3].data[i];
           }
       }
    }
    if(!ring.whole&&!first){
#pragma unroll
       for(int j=0;j<3;j++){
          const int pos=tokens-3+j;
          Pack last;
          last.bits=*reinterpret_cast<const V*>(x+std::int64_t(pos)*channels);
#pragma unroll
          for(int i=0;i<Vec;i++)ring.at(pos,c+i)=last.data[i];
       }
    }
}
void trial(int T,int C,int Bn,int kind){
 const bool live=kind==1, routed=kind!=0;
 const int row=live?inkling2_conv_rows(T):kind==0?4:T<=16?8:16;
 const int stride=C+17,slot=stride*row+39;
 Buf<int> pos(T*Bn), slots(Bn), stored(Bn);
 Buf<B> raw(size_t(C)*T*Bn), ring(size_t(slot)*Bn);
 Buf<float> coeff(4*C);
 auto x=vals<B>(raw.n,1.f),state=vals<B>(ring.n,1.f);
 auto w=vals<float>(4*C,.4f);
 std::vector<int> refpos(T*Bn),idx(Bn),keep(Bn);
 for(int b=0;b<Bn;b++){
   for(int t=0;t<T;t++)refpos[b*T+t]=117+43*b+t;
   idx[b]=Bn-1-b;
   keep[b]=b%3?T-(b%7):T/2;
 }
 slots.up(idx);pos.up(refpos);stored.up(keep);coeff.up(w);
 Inkling2ConvState st{ring.p,stride,row,slot,routed?slots.p:nullptr,pos.p,live?stored.p:nullptr};
 const float scale=1.f/std::sqrt(5.f);
 auto expected=state;
 std::vector<B> reference;
 for(int b=0;b<Bn;b++)for(int t=0;t<T;t++)if(live?t<keep[b]:t>=T-3){
   int off=(routed?idx[b]:b)*slot+((refpos[b*T]+t)&(row-1))*stride;
   std::copy(x.data()+(b*T+t)*C,x.data()+(b*T+t+1)*C,expected.data()+off);
 }
 Buf<B> out(raw.n),orig(raw.n),orig_ring(ring.n);
 orig.up(x);orig_ring.up(state);
 auto restore=[&](){
   CK(cudaMemcpyAsync(raw.p,orig.p,raw.n*sizeof(B),cudaMemcpyDeviceToDevice,s));
   CK(cudaMemcpyAsync(ring.p,orig_ring.p,ring.n*sizeof(B),cudaMemcpyDeviceToDevice,s));
 };
 const bool frame=C%32==0&&T>=32&&C*Bn<=128*sms;
 const bool run=T>=256;
 for(int id:{8,9,10,11,12})
 {
  auto launch=[&](bool cand){
    if(cand&&run){
      auto tile=[&]<int step,int vec>(){
          dim3 grid(((C/vec)+127)/128,Bn,(T+step-1)/step);
          conv_packet<step,vec><<<grid,128,0,s>>>(raw.p,coeff.p,st,out.p,C,T,scale);
      };
      if(id==8)tile.template operator()<8,2>();
      if(id==9)tile.template operator()<8,4>();
      if(id==10)tile.template operator()<16,2>();
      if(id==11)tile.template operator()<4,4>();
      if(id==12)tile.template operator()<4,8>();
    }
    else if(!frame)conv_kernel<8,false><<<dim3((C+255)/256,Bn),256,0,s>>>(raw.p,coeff.p,nullptr,1,st,raw.p,C,T,scale,nullptr);
    else conv_frame_kernel<<<dim3(C/32,Bn),256,0,s>>>(raw.p,coeff.p,st,C,T,scale);
  };
  raw.up(x);ring.up(state);
  check(launch,[&](bool cand){
    auto y=cand&&run?out.get():raw.get();if(cand&&run)compare(x,raw.get());compare(expected,ring.get());
    if(!cand){
      reference=y;
      for(int b=0;b<Bn;b++)for(int t=0;t<T;t++)for(int c:{0,1,15,16,C/2,C-2,C-1}){
         const int r=(routed?idx[b]:b)*slot;
         double val=float(x[(b*T+t)*C+c]);
         for(int j=0;j<4;j++){
           const int u=t-3+j;
           val+=double(w[4*c+j])*float(u<0?state[r+((refpos[b*T]+u)&(row-1))*stride+c]:x[(b*T+u)*C+c]);
         }
         val/=std::sqrt(5.);
         VALID(std::abs(val-float(y[(b*T+t)*C+c]))<.004*std::abs(val)+.000001);
      }
    }else compare(reference,y);
    raw.up(x);ring.up(state);
  });
  auto lbl="w"+std::to_string(id);bench_restore(lbl.c_str(),T,Bn,C,run?(frame?1:2):0,kind,1,launch,restore);
 }
}
void run(){
 for(int T:{255,256,512,791,1024,1527,2048,3075,4096})for(int C:{1024,2304,4096}){
   trial(T,C,1,0);trial(T,C,1,3);
   if(T<=1024)trial(T,C,1,1);
 }
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");ik::run();CK(cudaStreamDestroy(s));return 0;}
