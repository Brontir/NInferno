#include "bench.h"
#include <cooperative_groups.h>
namespace ple {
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

template <int Rows>
__global__ void ple_chain_sweep_kernel(PostArgs a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.z, r = blockIdx.y % 3;
    const int t = blockIdx.y / 3 * (3 * Rows) + r;
    if (t >= a.T) return;
    const int s = c / a.hidden, i = c - s * a.hidden;
    const int slot = a.slots ? a.slots[b] : b;
    auto* hist     = a.state + std::int64_t(slot) * a.slot_stride + c;
    const float wn = a.norm_conv[c];
    const float4 w = reinterpret_cast<const float4*>(a.conv)[c];
    auto value     = [&](int row) {
        return __bfloat162float(a.value[std::int64_t(b * a.T + row) * a.value_ld + i]);
    };
    auto norm = [&](int row) { return value(row) * a.part[(b * a.T + row) * 4 + s].y * wn; };
    float x[Rows + 3];
#pragma unroll
    for (int l = 0; l < 3; l++) {
        x[l] = t < 3 ? hist[std::int64_t(r + 3 * l) * a.channels] : norm(t - 9 + 3 * l);
    }
#pragma unroll
    for (int l = 0; l < Rows; l++) {
        int row = t + l * 3;
        if (row < a.T) {
            const auto part = a.part[(b * a.T + row) * 4 + s];
            float v         = value(row);
            x[l + 3]        = v * part.y * wn;
            float y         = w.w * x[l + 3];
            y               = fmaf(w.z, x[l + 2], y);
            y               = fmaf(w.y, x[l + 1], y);
            y               = fmaf(w.x, x[l], y);
            const auto at   = std::int64_t(b * a.T + row) * a.channels + c;
            a.r_out[at]     = a.r_in[at] + (v * part.x + y * sigmoid(y));
        }
    }
    // Only the first tile reads these three planes. Their replacements
    // depend solely on values and factors from the tail, never on a residual.
    if (t < 3) {
#pragma unroll
        for (int m = 0; m < 3; m++) {
            int plane                              = r + 3 * m;
            hist[std::int64_t(plane) * a.channels] = norm(a.T - 9 + plane);
        }
    }
}


struct PackedPost {
    float* state[8];
    int start[9];
};

// Keep each 256-channel sum in the order of its eight original
// warp sums. Each pair of warps stages half a chunk per warp.
template<int Chunks>
__global__ void packed_gate_kernel(PostArgs a){
    const int row=blockIdx.x/4,s=blockIdx.x%4,warp=threadIdx.x/32,lane=threadIdx.x%32;
    const int chunk=warp/2,side=warp%2;
    const int col=128*warp+lane;
    __shared__ float4 red[Chunks][8];
#pragma unroll
    for(int q=0;q<4;q++){
        const int c=s*a.hidden+col+q*32;
        float k=__bfloat162float(a.key[std::int64_t(row)*a.key_ld+c]);
        float r=a.r_in[std::int64_t(row)*a.channels+c];
        float v=__bfloat162float(a.value[std::int64_t(row)*a.value_ld+col+q*32]);
        float4 w={warp_sum(k*k),warp_sum(r*r),warp_sum((k*a.norm_key[c])*(r*a.norm_query[c])),warp_sum(v*v)};
        if(lane==0)red[chunk][side*4+q]=w;
    }
    __syncthreads();
    __shared__ float4 partial[Chunks],squares[Chunks];
    if(threadIdx.x<Chunks){
        const int i=threadIdx.x;
        float4 sum=red[i][0];
#pragma unroll
        for(int j=1;j<8;j++){
            sum.x+=red[i][j].x;
            sum.y+=red[i][j].y;
            sum.z+=red[i][j].z;
        }
        partial[i]=sum;
        squares[i]=make_float4(red[i][0].w+red[i][1].w,red[i][2].w+red[i][3].w,
                               red[i][4].w+red[i][5].w,red[i][6].w+red[i][7].w);
    }
    __syncthreads();
    if(threadIdx.x==0){
        float sk=0,sr=0,sd=0,sv=0;
#pragma unroll
        for(int i=0;i<Chunks;i++){
            sk+=partial[i].x;sr+=partial[i].y;sd+=partial[i].z;
            sv+=squares[i].x;sv+=squares[i].y;sv+=squares[i].z;sv+=squares[i].w;
        }
        const float h=1.f/float(a.hidden);
        const float rk=1.f/sqrtf(sk*h+a.eps),rq=1.f/sqrtf(sr*h+a.eps);
        const float sc=sd*rk*rq/sqrtf(float(a.hidden));
        const float sg=sc>0?1.f:sc<0?-1.f:0.f;
        const float g=sigmoid(sg*sqrtf(fmaxf(fabsf(sc),1.e-6f)));
        a.part[row*4+s]=make_float4(g,g/sqrtf(g*g*(sv*h)+a.eps),0.f,0.f);
    }
}

// A group handles one residue of the stride-three convolution.
// Its three values form a shift register regardless of prompt length.
template<int Channels>
__global__ void packed_history_kernel(PostArgs a,const __grid_constant__ PackedPost rows){
    const int b=blockIdx.y,c=blockIdx.x*Channels+threadIdx.x%Channels,r=threadIdx.x/Channels;
    const int stream=c/a.hidden,i=c%a.hidden,first=rows.start[b],n=rows.start[b+1]-first;
    float* const history=rows.state[b]+c;
    const float wn=a.norm_conv[c];
    const auto weight=reinterpret_cast<const float4*>(a.conv)[c];
    float u=history[r*a.channels],v=history[(r+3)*a.channels],w=history[(r+6)*a.channels];
    for(int t=r;t<n;t+=3){
        const auto factor=a.part[(first+t)*4+stream];
        float x=__bfloat162float(a.value[std::int64_t(first+t)*a.value_ld+i]);
        float newest=x*factor.y*wn;
        float z=weight.w*newest;
        z=fmaf(weight.z,w,z);
        z=fmaf(weight.y,v,z);
        z=fmaf(weight.x,u,z);
        const auto at=std::int64_t(first+t)*a.channels+c;
        a.r_out[at]=a.r_in[at]+(x*factor.x+z*sigmoid(z));
        u=v;v=w;w=newest;
    }
    // When the prompt is not a multiple of three the writer and
    // reader of a history plane belong to different warp groups.
    __syncthreads();
    const int q=(r+3-(n%3))%3;
    history[q*a.channels]=u;
    history[(q+3)*a.channels]=v;
    history[(q+6)*a.channels]=w;
}
void trial(int T,int Bn,int H,bool packed,bool skew,bool direct=false){
 int C=4*H,ld=H+C+(packed?0:16),stride=10*C+8;
 int N=0;PackedPost rows{};
 Buf<float> hist(stride*(Bn+2)),weights(7*C);
 for(int i=0;i<Bn;i++){rows.start[i]=N;N+=i?(skew?std::max(1,T>>i):std::max(1,T-(7*i+T)%std::max(1,std::min(T,17)))):T;rows.state[i]=hist.p+(Bn-i)*stride;}
 rows.start[Bn]=N;
 Buf<float> res(N*C);Buf<B> kv(ld*N);Buf<float4> parts((C/256)*N);
 auto x=vals<float>(res.n,.5f),y=vals<float>(hist.n,.5f),w=vals<float>(weights.n,.5f);auto input=vals<B>(kv.n,.5f);
 weights.up(w);kv.up(input);
 PostArgs a{kv.p,ld,kv.p+C,ld,res.p,res.p,weights.p,weights.p+C,weights.p+2*C,weights.p+3*C,1.e-6f,hist.p,stride,nullptr,nullptr,nullptr,parts.p,T,Bn,N,H,H/256,C/256,C};
 std::vector<PostArgs> args;
 using Kernel=void(*)(PostArgs);
 Kernel ff[8];int count[8];
 for(int b=0;b<Bn;b++){
   int first=rows.start[b],n=rows.start[b+1]-first;
   PostArgs p=a;p.r_in=p.r_out=res.p+first*C;p.key=kv.p+first*ld;p.value=p.key+C;
   p.state=rows.state[b];p.T=n;p.N=n;p.B=1;
   args.push_back(p);
   ff[b]=n==1?(H==2048?ple_post_kernel<false,8,true>:ple_post_kernel<false,10,true>):n*p.blocks>=4096?ple_post_kernel<true>:H==2048?ple_post_kernel<false,8>:ple_post_kernel<false,10>;
   int occ;CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,ff[b],256,0));
   count[b]=std::min(n*p.blocks,sms*occ);
 }
 std::vector<float> result,after;
 for(int op:{42}){
   auto launch=[&](bool cand){
      if(cand){
        if(H==2048)packed_gate_kernel<8><<<N*4,512,0,s>>>(a);else packed_gate_kernel<10><<<N*4,640,0,s>>>(a);
        if(op==42)packed_history_kernel<32><<<dim3(C/32,Bn),96,0,s>>>(a,rows);
      }else{
        for(int b=0;b<Bn;b++){
           auto& p=args[b];
           if(p.T>=128||(direct&&p.T>=9)){
              if(H==2048)ple_stream_kernel<8><<<p.N*4,256,0,s>>>(p);else ple_stream_kernel<10><<<p.N*4,320,0,s>>>(p);
              ple_chain_sweep_kernel<6><<<dim3(C/128,3*((p.T+17)/18)),128,0,s>>>(p);
           }else{
              void* argv[]={&p};
              CK(cudaLaunchCooperativeKernel((const void*)ff[b],count[b],256,argv,0,s));
           }
        }
      }
   };
   auto checkit=[&](bool cand){res.up(x);hist.up(y);launch(cand);};
   check(checkit,[&](bool cand){
     auto r=res.get(),h=hist.get();
     if(!cand){
       result=r;after=h;
       for(int b=0;b<Bn;b++){
          std::vector<double> state(9*C),next(C);
          std::copy_n(y.begin()+(Bn-b)*stride,9*C,state.begin());
          for(int row=rows.start[b];row<rows.start[b+1];row++){
             auto src=input.data()+row*ld;
             for(int stream=0;stream<4;stream++){
               double sk=0,sr=0,sd=0,sv=0;
               for(int i=0;i<H;i++){
                  int c=stream*H+i;
                  double k=float(src[c]),v=float(src[C+i]),rr=x[row*C+c];
                  sk+=k*k;sr+=rr*rr;sd+=k*w[c]*rr*w[C+c];sv+=v*v;
               }
               double z=sd/sqrt((sk/H+1.e-6)*(sr/H+1.e-6)*H);
               double gate=1./(1+exp(-(z<0?-1:z>0?1:0)*sqrt(std::max(std::abs(z),1.e-6))));
               for(int i=0;i<H;i++){
                  int c=stream*H+i;
                  double v=float(src[C+i]),u=v*gate/sqrt(gate*gate*sv/H+1.e-6)*w[2*C+c];
                  next[c]=u;
                  auto ww=w.data()+3*C+4*c;
                  double conv=ww[3]*u+ww[2]*state[6*C+c]+ww[1]*state[3*C+c]+ww[0]*state[c];
                  VALID(std::abs(x[row*C+c]+v*gate+conv/(1+exp(-conv))-r[row*C+c])<7.e-4);
               }
             }
             std::move(state.begin()+C,state.end(),state.begin());
             std::copy_n(next.begin(),C,state.begin()+8*C);
          }
          for(int i=0;i<9*C;i++)VALID(std::abs(h[(Bn-b)*stride+i]-state[i])<7.e-4);
       }
     }
     else{compare(result,r);compare(after,h);}
   });
   auto name="w"+std::to_string(op)+"f";
   bench(name.c_str(),T,Bn,H,N,int(packed)+2*int(skew)+4*int(direct),T>32?2:5,launch);
 }
}
void run(){
 for(int h:{2048,2560})for(int b:{4,5,7,8}){
    for(int t:{1,2,4,8,11,18,26,31,33,64,92,127})trial(t,b,h,t%2,false);
    for(int t:{8,19,80,127})trial(t,b,h,true,true);
    for(int t:{20,29,81})trial(t,b,h,false,false,true);
 }
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");ple::run();CK(cudaStreamDestroy(s));return 0;}
