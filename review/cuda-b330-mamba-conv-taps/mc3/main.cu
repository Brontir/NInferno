#include "tim.cuh"
namespace pdl{__device__ void trigger_dependents(){} __device__ void wait_for_dependencies(){}}
__device__ __forceinline__ float mbfloat(const __nv_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ float silu(float v) { return v / (1.0F + __expf(-v)); }

// ---------------------------------------------------------------------------------------------
// Short rows stay sequential. In prefill, a tile reads its own three-column halo
// from the immutable projection. Only tile zero touches the persistent window,
// so no CTA has to wait on another CTA.

template <int Tile, bool Strip = false>
__global__ void
conv_kernel(const __nv_bfloat16* x, std::int64_t ldx, const __nv_bfloat16* __restrict__ w,
            const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ states,
            const std::int32_t* __restrict__ slots, int channels, int row_tokens,
            __nv_bfloat16* __restrict__ out, __nv_bfloat16* __restrict__ record) {
    // The scan that follows joins this kernel by PDL and waits for it before it reads anything this
    // kernel writes; letting it launch now puts its state loads under this kernel.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int b = static_cast<int>(blockIdx.y);
    if (c >= channels) return;
    const int first       = Tile * blockIdx.z;
    __nv_bfloat16* window = states + static_cast<std::int64_t>(slots[b]) * 3 * channels + c;
    float u0, u1, u2;
    if (first == 0) {
        u0 = mbfloat(window[0]);
        u1 = mbfloat(window[channels]);
        u2 = mbfloat(window[2 * channels]);
    }
    const float w0 = mbfloat(w[4 * c]), w1 = mbfloat(w[4 * c + 1]), w2 = mbfloat(w[4 * c + 2]), w3 = mbfloat(w[4 * c + 3]);
    const float b0 = bias != nullptr ? mbfloat(bias[c]) : 0.0F;
    // Launched as a programmatic dependent of the input projection (mamba2_conv's join_previous),
    // which writes x: the window (the previous token's) and the weights are read before the wait.
    // In a plain launch the wait returns at once.
    pdl::wait_for_dependencies();
    const std::int64_t start = static_cast<std::int64_t>(b) * row_tokens;
    if (first != 0) {
        u0 = mbfloat(x[(start + first - 3) * ldx + c]);
        u1 = mbfloat(x[(start + first - 2) * ldx + c]);
        u2 = mbfloat(x[(start + first - 1) * ldx + c]);
    }
    const int end   = Tile ? min(first + Tile, row_tokens) : row_tokens;
    const auto step = [&](int j, __nv_bfloat16 raw) {
        const std::int64_t col = static_cast<std::int64_t>(b) * row_tokens + j;
        if (record != nullptr) record[col * channels + c] = raw;
        const float u3 = mbfloat(raw);
        float acc = b0;
        acc = fmaf(w0, u0, acc);
        acc = fmaf(w1, u1, acc);
        acc = fmaf(w2, u2, acc);
        acc = fmaf(w3, u3, acc);
        out[col * channels + c] = __float2bfloat16_rn(silu(acc));
        u0 = u1;
        u1 = u2;
        u2 = u3;
    };
    int j = first;
    if constexpr (Strip) {
        // Fetch a strip of raw columns in parallel, then use the same ordered
        // four FMAs and shift register as the scalar tail.
        for (; j + 4 <= end; j += 4) {
            __nv_bfloat16 raw[4];
#pragma unroll
            for (int i = 0; i < 4; i++) raw[i] = x[(start + j + i) * ldx + c];
#pragma unroll
            for (int i = 0; i < 4; i++) step(j + i, raw[i]);
        }
    }
    for (; j < end; ++j) step(j, x[(start + j) * ldx + c]);
    if (record != nullptr) return; // verify: the window stays the source's
    if constexpr (Tile != 0) {
        if (first != 0) return;
        // The entire row has at least three tokens. Its new window is raw input.
        u0 = mbfloat(x[(start + row_tokens - 3) * ldx + c]);
        u1 = mbfloat(x[(start + row_tokens - 2) * ldx + c]);
        u2 = mbfloat(x[(start + row_tokens - 1) * ldx + c]);
    }
    window[0]            = __float2bfloat16_rn(u0);
    window[channels]     = __float2bfloat16_rn(u1);
    window[2 * channels] = __float2bfloat16_rn(u2);
}
template <int Tile, bool Strip = false, int Columns = 0>
__global__ void
taps_kernel(const __nv_bfloat16* x, std::int64_t ldx, const __nv_bfloat16* __restrict__ w,
            const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ states,
            const std::int32_t* __restrict__ slots, int channels, int row_tokens,
            __nv_bfloat16* __restrict__ out, __nv_bfloat16* __restrict__ record) {
    // The scan that follows joins this kernel by PDL and waits for it before it reads anything this
    // kernel writes; letting it launch now puts its state loads under this kernel.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int b = static_cast<int>(blockIdx.y);
    if (c >= channels) return;
    const int first       = Tile * blockIdx.z;
    __nv_bfloat16* window = states + static_cast<std::int64_t>(slots[b]) * 3 * channels + c;
    float u0, u1, u2;
    if (first == 0) {
        u0 = mbfloat(window[0]);
        u1 = mbfloat(window[channels]);
        u2 = mbfloat(window[2 * channels]);
    }
    float w0, w1, w2, w3;
    if constexpr (Columns) {
        const auto packet = reinterpret_cast<const uint2*>(w)[c];
        w0                = __uint_as_float(packet.x << 16);
        w1                = __uint_as_float(packet.x & 0xffff0000u);
        w2                = __uint_as_float(packet.y << 16);
        w3                = __uint_as_float(packet.y & 0xffff0000u);
    } else {
        w0 = mbfloat(w[4 * c]);
        w1 = mbfloat(w[4 * c + 1]);
        w2 = mbfloat(w[4 * c + 2]);
        w3 = mbfloat(w[4 * c + 3]);
    }
    const float b0 = bias != nullptr ? mbfloat(bias[c]) : 0.0F;
    // Launched as a programmatic dependent of the input projection (mamba2_conv's join_previous),
    // which writes x: the window (the previous token's) and the weights are read before the wait.
    // In a plain launch the wait returns at once.
    pdl::wait_for_dependencies();
    const std::int64_t start = static_cast<std::int64_t>(b) * row_tokens;
    if (first != 0) {
        u0 = mbfloat(x[(start + first - 3) * ldx + c]);
        u1 = mbfloat(x[(start + first - 2) * ldx + c]);
        u2 = mbfloat(x[(start + first - 1) * ldx + c]);
    }
    const int end   = Tile ? min(first + Tile, row_tokens) : row_tokens;
    const auto step = [&](int j, __nv_bfloat16 raw) {
        const std::int64_t col = static_cast<std::int64_t>(b) * row_tokens + j;
        if (record != nullptr) record[col * channels + c] = raw;
        const float u3 = mbfloat(raw);
        float acc = b0;
        acc = fmaf(w0, u0, acc);
        acc = fmaf(w1, u1, acc);
        acc = fmaf(w2, u2, acc);
        acc = fmaf(w3, u3, acc);
        out[col * channels + c] = __float2bfloat16_rn(silu(acc));
        u0 = u1;
        u1 = u2;
        u2 = u3;
    };
    int j = first;
    if constexpr (Columns) {
        // A short row fits in one stencil. Issue all independent raw
        // loads before the ordered FMAs, including an incomplete strip.
        __nv_bfloat16 raw[Columns];
#pragma unroll
        for (int i = 0; i < Columns; ++i) raw[i] = x[(start + i) * ldx + c];
#pragma unroll
        for (int i = 0; i < Columns; ++i) step(i, raw[i]);
    } else {
        if constexpr (Strip) {
            // Fetch a strip of raw columns in parallel, then use the same ordered
            // four FMAs and shift register as the scalar tail.
            for (; j + 4 <= end; j += 4) {
                __nv_bfloat16 raw[4];
#pragma unroll
            for (int i = 0; i < 4; i++) raw[i] = x[(start + j + i) * ldx + c];
#pragma unroll
            for (int i = 0; i < 4; i++) step(j + i, raw[i]);
        }
    }
    for (; j < end; ++j) step(j, x[(start + j) * ldx + c]);
    }
    if (record != nullptr) return; // verify: the window stays the source's
    if constexpr (Tile != 0) {
        if (first != 0) return;
        // The entire row has at least three tokens. Its new window is raw input.
        u0 = mbfloat(x[(start + row_tokens - 3) * ldx + c]);
        u1 = mbfloat(x[(start + row_tokens - 2) * ldx + c]);
        u2 = mbfloat(x[(start + row_tokens - 1) * ldx + c]);
    }
    window[0]            = __float2bfloat16_rn(u0);
    window[channels]     = __float2bfloat16_rn(u1);
    window[2 * channels] = __float2bfloat16_rn(u2);
}

using H=__nv_bfloat16;
void run(int c,int t,int b,int rec,int bias){
 int ld=c+c/2+128;
 Buf<H> x(ld*t*b),w(4*c),z(c),y(c*t*b),o(c*t*b),st(3*c*(b+2));
 Buf<int> sl(b);for(int i=0;i<b;i++)sl.cpu[i]=b-i;sl.put();
 x.fillbf();w.fillbf();z.fillbf();st.fillbf();
 auto start=st.cpu,final=start,exp=y.cpu,raw=y.cpu;
 for(int k=0;k<b;k++)for(int a=0;a<c;a++){
  auto input=[&](int i){return i<0?start[(sl.cpu[k]*3+3+i)*c+a]:x.cpu[(k*t+i)*ld+a];};
  for(int j=0;j<t;j++){
    float q=bias?float(z.cpu[a]):0;
    for(int i=0;i<4;i++)q=fmaf(float(w.cpu[4*a+i]),float(input(j+i-3)),q);
    exp[(k*t+j)*c+a]=__float2bfloat16_rn(q/(1.f+expf(-q)));
    raw[(k*t+j)*c+a]=input(j);
  }
  if(!rec)for(int j=0;j<3;j++)final[(sl.cpu[k]*3+j)*c+a]=input(t-3+j);
 }
 vector<H> truth;
 auto reset=[&]{y.clear();o.clear();st.cpu=start;st.put();};
 auto oracle=[&]{
  st.get();y.get();o.get();
  EQ(!memcmp(final.data(),st.cpu.data(),2*final.size()),t);
  if(rec)EQ(!memcmp(raw.data(),o.cpu.data(),2*raw.size()),t);
  for(int i=0;i<t*b*c;i++)EQ(abs(float(exp[i])-float(y.cpu[i]))<0.008f*max(1.f,abs(float(exp[i]))),i);
  if(truth.empty())truth=y.cpu;
  else EQ(!memcmp(truth.data(),y.cpu.data(),truth.size()*2),c);
 };
 auto fire=[&](auto fn,int th,int tile){
  fn<<<dim3(c/th,b,(t+tile-1)/tile),th,0,ST>>>(x.d,ld,w.d,bias?z.d:nullptr,st.d,sl.d,c,t,y.d,rec?o.d:nullptr);
 };
 Jobs jobs={{"stock",[&]{fire(t>=16?(t%8==0&&!rec?conv_kernel<8,true>:conv_kernel<8>):(t>=4?conv_kernel<0,true>:conv_kernel<0>),128,t>=16?8:t);}}};
 auto add=[&]<int N>(int th){
  jobs.push_back({"t"+to_string(N)+"b"+to_string(th),[&,th]{fire(taps_kernel<0,false,N>,th,N);}});
 };
 if(t==1)add.operator()<1>(128);
if(t==2)add.operator()<2>(128);
if(t==3)add.operator()<3>(128);
if(t==4)add.operator()<4>(128);
if(t==5)add.operator()<5>(128);
if(t==6)add.operator()<6>(128);
if(t==7)add.operator()<7>(128);
if(t==8)add.operator()<8>(128);
if(t==9)add.operator()<9>(128);
if(t==10)add.operator()<10>(128);
if(t==11)add.operator()<11>(128);
if(t==12)add.operator()<12>(128);
if(t==13)add.operator()<13>(128);
if(t==14)add.operator()<14>(128);
if(t==15)add.operator()<15>(128);

 bench("taps",to_string(t)+"-"+to_string(c)+"-"+to_string(b)+"-"+to_string(rec)+"-"+to_string(bias),jobs,reset,oracle,t>24?3:12,t>24?2:4);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int t:{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15})for(int c:{2048,4096,6144,7168,8192,10240,12288,16384})for(int b:{1,2,4,8})for(int rec:{0,1})run(c,t,b,rec,(c==6144||c==8192||c==16384));}
