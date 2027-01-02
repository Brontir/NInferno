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

struct ConvPlane {
    __nv_bfloat16* data;
    const float* weight;
    const __nv_bfloat16* taps;
    Inkling2ConvState state;
};

// A block owns 32 channels of one sequence for the entire call. Each
// warp supplies the raw input for one token, before any in-place stores. The
// call is longer than the ring: it writes its last three inputs.
template <int Strip, bool Dynamic>
__global__ void conv_strip_kernel(ConvPlane key, ConvPlane value, int channels, int tokens,
                                  int heads, float scale) {
    const auto p = blockIdx.z == 0 ? key : value;
    const int b = blockIdx.y, c = blockIdx.x * 32 + threadIdx.x % 32;
    const int lane = threadIdx.x % 32, r = threadIdx.x / 32;
    const int head = Dynamic ? c / (channels / heads) : 0;
    const ConvRing ring(p.state, b, tokens);
    const auto base = std::int64_t(b) * tokens;
    __shared__ float history[Strip + 3][32];
    float carry    = r < 3 ? ring.read(r - 3, c) : 0.f;
    const float w0 = p.weight[4 * c], w1 = p.weight[4 * c + 1], w2 = p.weight[4 * c + 2],
                w3 = p.weight[4 * c + 3];
    for (int start = 0;; start += Strip) {
        const int n      = min(Strip, tokens - start);
        const auto token = base + start + r;
        const auto i     = token * channels + c;
        const float x    = r < n ? bf(p.data, i) : 0.f;
        float a0, a1, a2, a3;
        if constexpr (Dynamic) {
            if (r < n) {
                const auto tap = (token * heads + head) * 4;
                a0             = bf(p.taps, tap);
                a1             = bf(p.taps, tap + 1);
                a2             = bf(p.taps, tap + 2);
                a3             = bf(p.taps, tap + 3);
            }
        }
        if (r < 3) history[r][lane] = carry;
        history[r + 3][lane] = x;
        __syncthreads();
        if (r < n) {
            const float u0 = history[r][lane], u1 = history[r + 1][lane], u2 = history[r + 2][lane];
            float y = x + w0 * u0 + w1 * u1 + w2 * u2 + w3 * x;
            if constexpr (Dynamic) y += a0 * x + a1 * u2 + a2 * u1 + a3 * u0;
            p.data[i] = __float2bfloat16(y * scale);
        }
        if (r < 3) carry = history[n + r][lane];
        if (tokens - start <= Strip) break;
        __syncthreads();
    }
    if (r < 3) ring.write(tokens - 3 + r, c, carry);
}

template <int Step, bool Dynamic>
__global__ void conv_pair_kernel(ConvPlane key, ConvPlane value, int channels, int tokens,
                                 int heads, float scale) {
    const auto p = blockIdx.z == 0 ? key : value;
    apply_conv<Step, Dynamic, false>(p.data, p.weight, p.taps, heads, p.state, p.data, channels,
                                     tokens, scale, nullptr);
}

// Every sample reads its four causal inputs before any sample
// can overwrite a raw value or a wrapped history entry.
__global__ void conv_parallel_kernel(ConvPlane key, ConvPlane value, int channels, int tokens,
                                     int heads, float scale) {
    const auto p = blockIdx.z == 0 ? key : value;
    const int b = blockIdx.y, c = blockIdx.x * 32 + threadIdx.x % 32;
    const int t    = threadIdx.x / 32;
    const int head = c / (channels / heads);
    const ConvRing ring(p.state, b, tokens);
    const auto token = std::int64_t(b) * tokens + t;
    const auto q     = (token * heads + head) * 4;
    float tap[4], raw[4], w[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        tap[j] = bf(p.taps, q + j);
        w[j]   = p.weight[4 * c + j];
        raw[j] = t >= 3 - j ? bf(p.data, (token + j - 3) * channels + c) : ring.read(t + j - 3, c);
    }
    __syncthreads();
    const float u0 = raw[0], u1 = raw[1], u2 = raw[2], x = raw[3];
    float y = x + w[0] * u0 + w[1] * u1 + w[2] * u2 + w[3] * x;
    y += tap[0] * x + tap[1] * u2 + tap[2] * u1 + tap[3] * u0;
    p.data[token * channels + c] = __float2bfloat16(y * scale);
    if (ring.whole ? t < ring.stored : t >= tokens - 3) ring.write(t, c, x);
}

struct JointConvRow {
    Inkling2ConvState state;
    int first,columns;
};
struct JointConvArgs {
    JointConvRow row[8];
};

template<int Step,bool Dynamic>
__global__ void joint_kv_kernel(ConvPlane key,ConvPlane value,float scale,
                                  const __grid_constant__ JointConvArgs rows){
    const auto& row=rows.row[blockIdx.y];
    const auto p=blockIdx.z?value:key;
    const int lane=threadIdx.x%32,warp=threadIdx.x/32,c=blockIdx.x*32+lane;
    const int n=row.columns;
    const ConvRing ring(row.state,0,n);
    const int h=blockIdx.z*1024+c;
    const int first=row.first;
    const float w0=p.weight[4*c],w1=p.weight[4*c+1],w2=p.weight[4*c+2],w3=p.weight[4*c+3];
    const int base=warp*Step;
    float x[Step+3];
    // Load every local strip including the three-column halo. A
    // short prompt can have idle warps but all meet at the barrier.
#pragma unroll
    for(int i=0;i<Step+3;i++){
        const int t=base+i-3;
        x[i]=t<0?ring.read(t,h):t<n?bf(p.data,(first+t)*1024+c):0.f;
    }
    __syncthreads();
#pragma unroll
    for(int i=0;i<Step;i++){
        const int t=base+i;
        if(t>=n)break;
        const int col=first+t;
        const float u0=x[i],u1=x[i+1],u2=x[i+2],xt=x[i+3];
        float y=xt+w0*u0+w1*u1+w2*u2+w3*xt;
        if constexpr(Dynamic){
            const int a=4*(col*8+c/128);
            y+=bf(p.taps,a)*xt+bf(p.taps,a+1)*u2+bf(p.taps,a+2)*u1+bf(p.taps,a+3)*u0;
        }
        p.data[col*1024+c]=__float2bfloat16(y*scale);
        if(ring.whole ||t>=n-3)ring.write(t,h,xt);
    }
}
void trial(int T,int Bn,int rows,bool dynamic,bool uneven=false){
 const int C=1024;
 int D=2*C+4608+(T%3==0?7:0),S=rows*D+(T%3==0?17:0),tokens=0;
 std::vector<int> pp,idx;
 Buf<B> ring(Bn*S),backup(ring.n);
 Buf<int> slots(Bn),pos(T*Bn);
 JointConvArgs args{};
 bool enabled=Bn>=2&&T<=128;
 for(int j=0;j<Bn;j++){
    int n=j?(uneven?std::max(8,T>>j):std::max(8,T-(j*5+T)%19)):T;
    idx.push_back(Bn-1-j);
    for(int t=0;t<n;t++)pp.push_back((j==1?0:115+13*j)+t);
    args.row[j]={Inkling2ConvState{ring.p,D,rows,S,slots.p+j,pos.p+tokens,nullptr},tokens,n};
    tokens+=n;
 }
 enabled=enabled&&Bn>=4&&2*tokens>=T*Bn;slots.up(idx);pp.resize(pos.n);pos.up(pp);
 Buf<B> x(tokens*2*C),raw(x.n),tap(tokens*64);
 Buf<float> coeff(8*C);
 auto u=vals<B>(x.n,.8f),r=vals<B>(ring.n,.7f),a=vals<B>(tap.n,.5f);
 auto w=vals<float>(8*C,.6f);
 raw.up(u);backup.up(r);tap.up(a);coeff.up(w);
 auto restore=[&](){CK(cudaMemcpyAsync(ring.p,backup.p,ring.n*2,cudaMemcpyDeviceToDevice,s));CK(cudaMemcpyAsync(x.p,raw.p,x.n*2,cudaMemcpyDeviceToDevice,s));};
 ConvPlane k{x.p,coeff.p,dynamic?tap.p:nullptr,{}},v{x.p+tokens*C,coeff.p+C*4,dynamic?tap.p+tokens*32:nullptr,{}};
 float scale=1.f/std::sqrt(dynamic?9.f:5.f);
 auto ref=r;
 for(int j=0;j<Bn;j++){
    auto q=args.row[j];
    int first=q.first,n=q.columns;
    for(int t=n+3<=rows?0:n-3;t<n;t++)
      for(int p=0;p<2;p++)std::copy_n(u.data()+((p*tokens+first+t)*C),C,ref.data()+idx[j]*S+((pp[first]+t)&(rows-1))*D+p*C);
 }
 for(int id:{35}){
  auto launch=[&](bool candidate){
    if(candidate&&enabled){
        auto go=[&]<int w>(){
           dim3 g(C/32,Bn,2);
           if(dynamic)joint_kv_kernel<w,true><<<g,((T+w-1)/w)*32,0,s>>>(k,v,scale,args);
           else joint_kv_kernel<w,false><<<g,((T+w-1)/w)*32,0,s>>>(k,v,scale,args);
        };
        if(T<=32)go.template operator()<4>();else go.template operator()<8>();
        return;
    }
    for(int j=0;j<Bn;j++){
         const auto& r=args.row[j];
         int n=r.columns;
         auto plane=[&](ConvPlane p,int offset){
            p.data+=r.first*C;
            if(p.taps)p.taps+=r.first*32;
            p.state=r.state.from(offset);
            return p;
         };
         auto a=plane(k,0),b=plane(v,C);
         if(n>=(dynamic?16:64)&&n+3>rows&&C<=64*sms){
            if(dynamic)conv_strip_kernel<16,true><<<dim3(C/32,1,2),512,0,s>>>(a,b,C,n,8,scale);
            else conv_strip_kernel<16,false><<<dim3(C/32,1,2),512,0,s>>>(a,b,C,n,8,scale);
         }
         else if(dynamic&&n>=4&&n<=32&&C<=512*sms/n)
            conv_parallel_kernel<<<dim3(C/32,1,2),32*n,0,s>>>(a,b,C,n,8,scale);
         else {
             int threads=conv_threads(dynamic,n);
             dim3 g((C+threads-1)/threads,1,2);
             if(dynamic)conv_pair_kernel<1,true><<<g,threads,0,s>>>(a,b,C,n,8,scale);
             else launch_static_conv(n,[&]<int N>(){conv_pair_kernel<N,false><<<g,threads,0,s>>>(a,b,C,n,8,scale);});
         }
    }

  };
  auto test=[&](bool c){restore();launch(c);};
  std::vector<B> old;
  check(test,[&](bool c){
       auto got=x.get();compare(ref,ring.get());
       if(c)compare(old,got);
       else {
         old=got;
         for(int j=0;j<Bn;j++){
           int first=args.row[j].first,n=args.row[j].columns;
           for(int p=0;p<2;p++)for(int t=0;t<n;t++)for(int d:{0,1,126,127,128,511,512,C-2,C-1}){
             int col=p*tokens+first+t;
             double val=float(u[col*C+d]);
             for(int lag=0;lag<=3;lag++){
                double v0=t<lag?float(r[idx[j]*S+((pp[first]+t-lag)&(rows-1))*D+p*C+d]):float(u[(col-lag)*C+d]);
                val+=v0*w[4*(p*C+d)+3-lag];
                if(dynamic)val+=v0*float(a[32*col+d/128*4+lag]);
             }
             val*=scale;
             VALID(std::abs(val-float(got[col*C+d]))<=1.e-6+.004*std::abs(val));
           }
         }
       }
  });
  auto label="w"+std::to_string(id)+"f";
  bench_restore(label.c_str(),T,Bn,8,rows,int(dynamic)+2*int(enabled)+4*int(uneven),T>=64?2:5,launch,restore);
 }
}
void run(){
 for(int t:{9,17,26,31,34,41,61,72,81,89,97,124,128,132})for(int b:{3,4,5,7,8})for(int r:{4,32})for(bool d:{false,true})trial(t,b,r,d);
 for(int t:{24,78,115})for(int b:{4,8})for(bool d:{false,true})trial(t,b,8,d,true);
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");ik::run();CK(cudaStreamDestroy(s));return 0;}
