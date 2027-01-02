#include "tim.cuh"
namespace ops{ constexpr float kQwen4HcHalfUnit=16.f; }
template <bool Rows>
__global__ void gdn_gating_kernel(const __nv_bfloat16* ba, const float* a_log, const float* dt_bias,
                                  float* g, float* beta, int heads, int tokens) {
    int h, t, i;
    if constexpr (Rows) {
        h = threadIdx.x;
        t = blockIdx.x * blockDim.y + threadIdx.y;
        if (t >= tokens) { return; }
        i = t * heads + h;
    } else {
        i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= heads * tokens) { return; }
        h = i % heads;
        t = i / heads;
    }
    const float b        = __bfloat162float(ba[t * 2 * heads + h]);
    const float a        = __bfloat162float(ba[t * 2 * heads + heads + h]) + dt_bias[h];
    const float softplus = a > 20.0F ? a : log1pf(expf(a));
    g[i]                 = -expf(a_log[h]) * softplus;
    beta[i]              = 1.0F / (1.0F + expf(-b));
}
template <class Four>
__global__ void residual_bf16_kernel(const Four* in, __nv_bfloat162* out, std::int64_t quads) {
    for (std::int64_t i = blockIdx.x * std::int64_t(blockDim.x) + threadIdx.x; i < quads;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        float4 v;
        if constexpr (std::is_same_v<Four, float4>) {
            v = in[i];
        } else {
            constexpr float unit = ops::kQwen4HcHalfUnit;
            const uint2 two      = in[i];
            const float2 a       = __half22float2(*reinterpret_cast<const __half2*>(&two.x));
            const float2 b       = __half22float2(*reinterpret_cast<const __half2*>(&two.y));
            v                    = make_float4(a.x * unit, a.y * unit, b.x * unit, b.y * unit);
        }
        out[2 * i]     = __floats2bfloat162_rn(v.x, v.y);
        out[2 * i + 1] = __floats2bfloat162_rn(v.z, v.w);
    }
}

// Four hidden rows and one shared embedding. On a thin grid, two
// independent CTAs each broadcast to two streams to shorten the
// embedding store tail. Both forms use the original 256-lane tree.
constexpr int kQwen4PackStreams = 4;

constexpr bool mtp_pack_pairs(int tokens, int sms) {
    return (kQwen4PackStreams + 2) * std::int64_t(tokens) <= sms;
}

template <int Rounds, bool Pairs = false>
__global__ void mtp_rows_kernel(const __nv_bfloat16* __restrict__ embedding,
                                const __nv_bfloat16* __restrict__ hidden,
                                const float* __restrict__ enorm, const float* __restrict__ hnorm,
                                float eps, int width, __nv_bfloat16* __restrict__ out) {
    constexpr int S      = kQwen4PackStreams;
    constexpr int copies = Pairs ? 2 : 1;
    const int H          = Pairs ? Rounds * 256 : width;
    const bool emb       = Pairs ? blockIdx.x < 2 : blockIdx.x == 0;
    const int s    = emb ? (Pairs ? int(blockIdx.x) * (S / copies) : 0) : int(blockIdx.x) - copies;
    const auto row = int(blockIdx.y) * S + s;
    const auto src = emb ? std::int64_t(blockIdx.y) * H : row * H;
    const auto* gain = emb ? enorm : hnorm + s * H;
    float values[Rounds], gains[Rounds];
    float sum = 0;
#pragma unroll
    for (int j = 0; j < Rounds; ++j) {
        const int c = threadIdx.x + 256 * j;
        if (c < H) {
            const auto idx = src + c;
            const float v  = __bfloat162float(emb ? embedding[idx] : hidden[idx]);
            gains[j]       = gain[c];
            values[j]      = v;
            sum += v * v;
        }
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    __shared__ __align__(16) float red[8];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    float inv;
    if constexpr (Pairs) {
        // Every warp reads the same eight sums of squares. The
        // original XOR-16 and XOR-8 partners are all positive zero.
        // Match XOR-4, XOR-2 and XOR-1 before the final rsqrt.
        const auto* partials = reinterpret_cast<const float4*>(red);
        const auto a = partials[0], b = partials[1];
        sum = ((a.x + b.x) + (a.z + b.z)) + ((a.y + b.y) + (a.w + b.w));
        inv = rsqrtf(__fadd_rn(__fdiv_rn(sum, float(H)), eps));
    } else {
        if (warp == 0) {
            sum = lane < 8 ? red[lane] : 0.f;
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            if (lane == 0) red[0] = rsqrtf(sum / float(H) + eps);
        }
        __syncthreads();
        inv = red[0];
    }
    const auto base = row * 2 * H;
#pragma unroll
    for (int j = 0; j < Rounds; ++j) {
        const int c = threadIdx.x + 256 * j;
        if (c < H) {
            const auto v = __float2bfloat16_rn(values[j] * inv * gains[j]);
            if (emb) {
#pragma unroll
                for (int p = 0; p < S / copies; ++p) out[base + p * 2 * H + c] = v;
            } else
                out[base + H + c] = v;
        }
    }
}

// One block a (column, stream): 2H outputs.
__global__ void mtp_pack_kernel(const __nv_bfloat16* embedding, const __nv_bfloat16* hidden,
                                const float* enorm, const float* hnorm, float eps, int H, int S,
                                __nv_bfloat16* out) {
    const int s            = blockIdx.x;
    const int t            = blockIdx.y;
    const __nv_bfloat16* e = embedding + std::size_t(t) * H;
    const __nv_bfloat16* h = hidden + (std::size_t(t) * S + s) * H;
    __nv_bfloat16* o       = out + (std::size_t(t) * S + s) * 2 * H;
    float se               = 0.0F;
    float sh               = 0.0F;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        const float ev = __bfloat162float(e[c]);
        const float hv = __bfloat162float(h[c]);
        se += ev * ev;
        sh += hv * hv;
    }
    __shared__ float red[2][32];
    for (int off = 16; off > 0; off >>= 1) {
        se += __shfl_xor_sync(0xffffffffU, se, off);
        sh += __shfl_xor_sync(0xffffffffU, sh, off);
    }
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (lane == 0) {
        red[0][warp] = se;
        red[1][warp] = sh;
    }
    __syncthreads();
    if (warp == 0) {
        const int warps = blockDim.x / 32;
        se              = lane < warps ? red[0][lane] : 0.0F;
        sh              = lane < warps ? red[1][lane] : 0.0F;
        for (int off = 16; off > 0; off >>= 1) {
            se += __shfl_xor_sync(0xffffffffU, se, off);
            sh += __shfl_xor_sync(0xffffffffU, sh, off);
        }
        if (lane == 0) {
            red[0][0] = rsqrtf(se / float(H) + eps);
            red[1][0] = rsqrtf(sh / float(H) + eps);
        }
    }
    __syncthreads();
    const float ie = red[0][0];
    const float ih = red[1][0];
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        o[c]     = __float2bfloat16_rn(__bfloat162float(e[c]) * ie * enorm[c]);
        o[H + c] = __float2bfloat16_rn(__bfloat162float(h[c]) * ih * hnorm[std::size_t(s) * H + c]);
    }
}

// Adjacent scalar lanes share a BF16 packet and keep separate partial sums.
template<int Runs>
__global__ void mtp_channels_kernel(const __nv_bfloat16* embedding, const __nv_bfloat16* hidden,
                                const float* enorm, const float* hnorm, float eps, int H, int S,
                                __nv_bfloat16* out) {
    const bool emb=blockIdx.x==0;
    const int s=emb?0:int(blockIdx.x)-1;
    const std::int64_t row=std::int64_t(blockIdx.y)*S+s;
    const auto* src=reinterpret_cast<const __nv_bfloat162*>(emb?embedding+std::int64_t(blockIdx.y)*H:hidden+row*H);
    const auto* gain=reinterpret_cast<const float2*>(emb?enorm:hnorm+std::int64_t(s)*H);
    auto* dst=reinterpret_cast<__nv_bfloat162*>(out+row*2*H);
    float2 v[Runs],g[Runs];float lo=0,hi=0;
#pragma unroll
    for(int j=0;j<Runs;++j){
        const int c=threadIdx.x+128*j;
        if(c<H/2){
            v[j]=__bfloat1622float2(src[c]);
            g[j]=gain[c];
            lo+=v[j].x*v[j].x;
            hi+=v[j].y*v[j].y;
        }
    }
#pragma unroll
    for(int d=8;d>0;d>>=1){
        lo+=__shfl_xor_sync(0xffffffffu,lo,d,16);
        hi+=__shfl_xor_sync(0xffffffffu,hi,d,16);
    }
    __shared__ __align__(16) float red[8];
    if(threadIdx.x%16==0)red[threadIdx.x/16]=lo+hi;
    __syncthreads();
    const auto a=reinterpret_cast<const float4*>(red)[0],b=reinterpret_cast<const float4*>(red)[1];
    const float sum=((a.x+b.x)+(a.z+b.z))+((a.y+b.y)+(a.w+b.w));
    const float inv=rsqrtf(sum/float(H)+eps);
#pragma unroll
    for(int j=0;j<Runs;++j){
        const int c=threadIdx.x+128*j;
        if(c<H/2){
            const auto o=__floats2bfloat162_rn(v[j].x*inv*g[j].x,v[j].y*inv*g[j].y);
            if(emb){
#pragma unroll
                for(int p=0;p<4;++p) dst[p*H+c]=o;
            }else dst[H/2+c]=o;
        }
    }
}

// Head and token are independent launch coordinates. Two rows share exp(A).
template<int Steps>
__global__ void gdn_gating_strip(const __nv_bfloat16* ba, const float* a_log, const float* dt_bias,
                                  float* g,float* beta,int heads,int tokens){
    const int h=threadIdx.x;
    const float scale=-expf(a_log[h]),bias=dt_bias[h];
#pragma unroll
    for(int j=0;j<Steps;++j){
        const int t=(blockIdx.x*Steps+j)*blockDim.y+threadIdx.y;
        if(t>=tokens)return;
        const auto i=std::int64_t(t)*heads+h;
        const float b=__bfloat162float(ba[i*2-h]);
        const float a=__bfloat162float(ba[i*2-h+heads])+bias;
        const float sp=a>20.0F?a:log1pf(expf(a));
        g[i]=scale*sp;
        beta[i]=1.0F/(1.0F+expf(-b));
    }
}

template<class T> void compare(Buf<T>& b,vector<T>& ref){
 b.get(); if(ref.empty()){ref=b.cpu;return;}
 if(memcmp(ref.data(),b.cpu.data(),ref.size()*sizeof(T))) {
   for(size_t i=0;i<ref.size();++i) if(memcmp(&ref[i],&b.cpu[i],sizeof(T))) {fprintf(stderr,"first diff %lld\n",(long long)i);exit(3);}
 }
}
int sm;
void qmtp(int h,int t){
 int n=h*t;
 Buf<bf> x(5*n),o(8*n+64);Buf<float>w(5*h);x.fillbf();for(float&v:w.cpu)v=(int(rng()%2049)-1024)/512.f;w.put();
 Jobs jobs;
 auto add=[&](string name,int blocks,int threads,auto f){jobs.push_back({name,[&,blocks,threads,f]{
 f<<<dim3(blocks,t),threads,0,ST>>>(x.d,x.d+n,w.d,w.d+h,1e-6f,h,4,o.d+32);
 }});};
 if(t<=256&&(h==2048||h==2560)){
  bool p=6*t<=sm;
  auto orig=p?(h==2048?mtp_rows_kernel<8,true>:mtp_rows_kernel<10,true>):(h==2048?mtp_rows_kernel<8>:mtp_rows_kernel<10>);
  jobs.push_back({"stock",[&,p,orig]{orig<<<dim3(p?6:5,t),256,0,ST>>>(x.d,x.d+n,w.d,w.d+h,1e-6f,h,o.d+32);}});
 }else add("stock",4,256,mtp_pack_kernel);
 if(h%2||(t<=256&&(h==2048||h==2560)&&6*t<=sm)) jobs.push_back({"same",jobs[0].second}); else add("lanes",5,128,h<=2048?mtp_channels_kernel<8>:h<=2560?mtp_channels_kernel<10>:h<=3072?mtp_channels_kernel<12>:mtp_channels_kernel<16>);
 vector<bf>ref;bench("mtp",to_string(h)+"-"+to_string(t)+"-"+to_string(sm),jobs,[&]{o.clear();},[&]{compare(o,ref);},t<=16?16:t<=128?6:2,3);
}
void ggtest(int h,int t){
 int n=h*t;
 Buf<bf> x(2*n);Buf<float>w(2*h),o(2*n+64);x.fillbf();
 for(float&v:w.cpu)v=(int(rng()%2049)-1024)/512.f;w.put();
 for(int i=0;i<2*n;i+=71)x.cpu[i]=__float2bfloat16((int(rng()%401)-200)/2.f);x.put();
 Jobs jobs;
 auto add=[&](string name,int b,int steps,auto f){int rows=b/h;jobs.push_back({name,[&,steps,rows,f]{
 const auto dim=steps?dim3(h,rows):dim3(256);
 int grid=steps?(t+rows*steps-1)/(rows*steps):(n+255)/256;
 f<<<grid,dim,0,ST>>>(x.d,w.d,w.d+h,o.d,o.d+n,h,t);
 }});};
 if(n<=4096&&h>=16&&h<=64&&h%16==0)add("stock",128,1,gdn_gating_kernel<true>);
 else add("stock",256,0,gdn_gating_kernel<false>);

 add("one",128,1,gdn_gating_strip<1>);add("full",256,1,gdn_gating_strip<1>);
 vector<float>ref;bench("gdn",to_string(h)+"-"+to_string(t)+"-"+to_string(sm),jobs,[&]{o.clear();},[&]{compare(o,ref);},t<512?24:8,3);
}

int main(int argc,char** argv){
 start(argc,argv);CK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,0));
 for(int h:{1024,1280,1536,1792,2048,2304,2560,2816,3072,3584,4096}){
   vector<int> ts{1,2,4,8,16,24,32,63,96,128,256,257,512,sm/6,sm/6+1};
   sort(ts.begin(),ts.end());ts.erase(unique(ts.begin(),ts.end()),ts.end());
   for(int t:ts)if(t>0)qmtp(h,t);
 }
 for(int h:{1030,2050,2302,3074,4094,2051})for(int t:{1,8,33,96})qmtp(h,t);
 for(int h:{16,24,32,40,48,56,64,80,96,112,128})for(int t:{1,8,64,128,256,512,1024,2048,4096,8192,sm*512/h+1,sm*1024/h+1})ggtest(h,t);
 finish();
}
