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

struct CaptureGrid {
    Inkling2ConvState initial;
    __nv_bfloat16* ring[2];
    std::int64_t stride[2];
    int end[3];
    int tokens;
};

// The first tile both reads and commits the initial ring. Later
// tiles read only the source projection, even across a checkpoint.
// Each extra CTA owns one physical ring row for both later stops.
template<int Step>
__global__ void capture_conv_kernel(const __nv_bfloat16* x,const float* w,const __nv_bfloat16* skip,
                                    __nv_bfloat16* out,int channels,float scale,
                                    const __grid_constant__ CaptureGrid p) {
    const int tiles=(p.tokens+Step-1)/Step;
    if(int(blockIdx.z)<tiles){
        // The first piece and the full span both wrap. Only tile
        // zero can write history. Keep its tail at the first cut.
        const int stop=blockIdx.z?p.tokens:p.end[0];
        apply_conv<Step,false,true,true>(x,w,nullptr,1,p.initial,out,channels,stop,scale,skip);
        return;
    }
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=channels)return;
    const int r=blockIdx.z-tiles,mask=p.initial.rows-1,origin=p.initial.positions[0];
    const auto lag=[&](int end){return ((origin-r)+(end-1))&mask;};
    const auto input=[&](int t){return __float2bfloat16(bf(x,std::int64_t(t)*channels+c));};
    // Rows changed concurrently by tile zero come from x. Do not
    // touch their ring cells, even when forwarding them unchanged.
    const int tail=lag(p.end[0]);
    __nv_bfloat16 value;
    if(tail<3)value=input(p.end[0]-1-tail);
    else value=static_cast<const __nv_bfloat16*>(p.initial.data)[r*p.initial.stride+c];
#pragma unroll
    for(int j=0;j<2;++j){
        if(!p.ring[j])break;
        const int end=p.end[j+1],length=end-p.end[j];
        const int row=lag(end);
        if(row<(length+3<=p.initial.rows?length:3))value=input(end-1-row);
        p.ring[j][r*p.stride[j]+c]=value;
    }
}
void trial(int first,int a,int b,int C,int rows){
 int T=first+a+b,P=b?3:2,R=rows,D=2*C+2048+((T&1)?7:0);
 int N=T*C,S=R*D+((T&1)?17:0),origin=63+T%27;
 Buf<B> ring(4*S),initial(4*S),raw(N),y(N),skip(N);
 Buf<int> pos(T);
 Buf<float> coeff(4*C);
 auto u=vals<B>(N,.9f),v=vals<B>(N,.8f),r=vals<B>(ring.n,.7f);auto w=vals<float>(4*C,.65f);
 std::vector<int> pp(T);
 for(int j=0;j<T;j++)pp[j]=origin+j;
 raw.up(u);skip.up(v);initial.up(r);pos.up(pp);coeff.up(w);
 const int slots[3]={2,1,3},ends[3]={first,first+a,T};
 auto at=[&](int j){return slots[j]*S+2048;};
 const auto restore=[&](){CK(cudaMemcpyAsync(ring.p,initial.p,ring.n*2,cudaMemcpyDeviceToDevice,s));};
 const auto state=[&](int i){
   Inkling2ConvState st{};st.data=ring.p+at(i);st.stride=D;st.rows=R;st.positions=pos.p+(i?ends[i-1]:0);
   return st;
 };
 auto plan=CaptureGrid{};
 plan.initial=state(0);plan.end[0]=first;plan.tokens=T;
 for(int j=1;j<P;j++){plan.end[j]=ends[j];plan.ring[j-1]=ring.p+at(j);plan.stride[j-1]=D;}
 const float scale=1.f/std::sqrt(5.f);
 auto ref=r;
 for(int p=0;p<P;p++){
   int end=ends[p],start=p?ends[p-1]:0;
   if(p)for(int j=0;j<R;j++)std::copy_n(ref.begin()+at(p-1)+j*D,C,ref.begin()+at(p)+j*D);
   for(int t=end-start+3<=rows?start:end-3;t<end;t++)
      std::copy_n(u.begin()+t*C,C,ref.begin()+at(p)+((origin+t)&(rows-1))*D);
 }

 const bool active=first>=8&&first>=R&&T<=2048&&R<=32&&C==2304;
 for(int id:{27}){
   auto launch=[&](bool candidate){
     auto go=[&]<int Step,int Threads>(){
        dim3 grid((C+Threads-1)/Threads,1,(T+Step-1)/Step+rows);
        capture_conv_kernel<Step><<<grid,Threads,0,s>>>(raw.p,coeff.p,skip.p,y.p,C,scale,plan);
     };
     if(candidate&&active){
        if(id==25)go.template operator()<4,256>();
        if(id==26)go.template operator()<4,128>();
        if(id==27)go.template operator()<8,128>();
        return;
     }
     for(int p=0;p<P;p++){
       if(p)CK(cudaMemcpy2DAsync(ring.p+at(p),2*D,ring.p+at(p-1),2*D,2*C,R,cudaMemcpyDeviceToDevice,s));
       const int before=p?ends[p-1]:0,len=ends[p]-before,q=before*C;
       int threads=conv_threads(false,len);
       auto step=[&]<int kStep,bool Tile=false>(){
          dim3 grid((C+threads-1)/threads,1,Tile?(len+kStep-1)/kStep:1);
          conv_kernel<kStep,false,true,Tile><<<grid,threads,0,s>>>(raw.p+q,coeff.p,nullptr,1,state(p),y.p+q,C,len,scale,skip.p+q);
       };
       if(len>=8)step.template operator()<4,true>();
       else launch_static_conv(len,step);
     }
   };
   std::vector<B> old;
   auto test=[&](bool c){restore();launch(c);};
   check(test,[&](bool c){
      auto got=y.get();auto h=ring.get();compare(ref,h);
      compare(u,raw.get());compare(v,skip.get());
      if(c)compare(old,got);
      else{
         old=got;y.reset();
         for(int l=0;l<T;++l)for(int ci:{0,1,2,C/2,C-2,C-1}){
             double val=float(u[l*C+ci]);
             for(int j=0;j<4;++j){
                int k=l-3+j;
                val+=double(w[4*ci+j])*float(k<0?r[at(0)+((origin+k)&(R-1))*D+ci]:u[k*C+ci]);
             }
             double y0=val/std::sqrt(5.0);
             double expect=y0+double(float(v[l*C+ci]));
             VALID(std::abs(expect-float(got[l*C+ci]))<=.00002+.005*(std::abs(expect)+std::abs(y0)));
         }
      }
   });
   auto name="w"+std::to_string(id)+"f";
   bench_restore(name.c_str(),T,P,C,R,a*256+b+65536*int(active),T>=512?3:12,launch,restore);
 }
}
void run(){
 for(int r:{4,8,16,32}){
    for(int f:{9,32,55,80,127,241,476,736,1021,1793,2045}){
       trial(f,1,0,2304,r);trial(f,7,8,2304,r);trial(f,2,1,2304,r);
       if(f<=736){trial(f,6,0,2304,r);trial(f,1,1,2304,r);trial(f,128,127,2304,r);}
    }
    trial(3,5,6,2304,r);trial(4096,2,1,2304,r);
 }
 trial(113,64,128,2304,64);trial(70,3,7,1792,4);
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");ik::run();CK(cudaStreamDestroy(s));return 0;}
