#include "tim.cuh"
constexpr int S=4;
__device__ __forceinline__ float sigmoidf_(float x) {
    constexpr float kMost = 0x1p120F;
    const float sum = 1.0F + expf(-x), d = sum > kMost ? kMost : sum; // a NaN stays one
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return fmaf(r, fmaf(-d, r, 1.0F), r);
}

__global__ void combine_kernel(const float* res, const __nv_bfloat16* block, const float* inject,
                               int hidden, long long count, float* out) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) { return; }
    const long long K = static_cast<long long>(S) * hidden;
    const int t = static_cast<int>(idx / K), k = static_cast<int>(idx % K);
    const int s = k / hidden, c = k % hidden;
    const float b = __bfloat162float(block[static_cast<long long>(t) * hidden + c]);
    out[idx]      = fmaf(2.0F * sigmoidf_(inject[t * S + s]), b, res[idx]);
}

// Reuse a block value across all four streams. A lane owns its column in every stream,
// so an in-place residual update never reads another lane's write.
template <class Output>
__global__ void combine_streams_kernel(const float* res, const __nv_bfloat16* block,
                                       const float* inject, int hidden, int tokens, Output* out) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= static_cast<unsigned>(hidden)) return;
    for (long long t = blockIdx.y; t < tokens; t += gridDim.y) {
        const float b = __bfloat162float(block[t * hidden + c]);
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const auto i = t * S + s, at = i * hidden + c;
            const float sum = fmaf(2.0F * sigmoidf_(inject[i]), b, res[at]);
            if constexpr (std::is_same_v<Output, float>)
                out[at] = sum;
            else
                out[at] = __float2bfloat16_rn(sum);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// A short row of the incoming PLE residual. All four streams
// own their columns even if the output aliases the residual.
__global__ void combine_slice_kernel(const float* res, const __nv_bfloat16* block, const float* inject,
int hidden, float* out) {
    const unsigned c=blockIdx.x*blockDim.x+threadIdx.x;
    const auto row = blockIdx.y;
    const auto at=static_cast<long long>(row)*hidden+c;
    const float b=__bfloat162float(block[static_cast<long long>(row/S)*hidden+c]);
    out[at]=fmaf(2.0F*sigmoidf_(inject[row]),b,res[at]);
}

void run(int H,int T,bool same) {
 int N=H*T*4;
 Buf<float> res(N+16),out(N+16),gate(T*4);
 Buf<bf> x(H*T);x.fillbf();
 for(auto&v:res.cpu)v=(int(rng()%2049)-1024)/512.f;
 auto init=res.cpu;
 for(auto&v:gate.cpu)v=(int(rng()%2049)-1024)/128.f;gate.put();
 float *d=same?res.d:out.d;
 vector<float> rc;
 Jobs jobs;
 int sms=0;CK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0));
 if(H>=2048&&H*T>=512*sms)return;
 jobs.emplace_back("stock",[&]{combine_kernel<<<N/256,256,0,ST>>>(res.d,x.d,gate.d,H,N,d);});
 jobs.emplace_back("t256",[&]{combine_slice_kernel<<<dim3(H/256,4*T),256,0,ST>>>(res.d,x.d,gate.d,H,d);});

 auto key=to_string(H)+"-"+to_string(T)+"-"+to_string(same);
 bench("comb",key,jobs,[&]{res.cpu=init;res.put();out.clear();},[&]{
  auto& v=same?res:out;v.get();
  if(rc.empty())rc=v.cpu;
  EQ(!memcmp(rc.data(),v.cpu.data(),(N+16)*4),1);
  if(same) EQ(!memcmp(rc.data()+N,init.data()+N,64),0);
  else for(int i=N;i<N+16;i++)EQ(!memcmp(&rc[i],"\301\301\301\301",4),i);
  for(int i=0;i<N;i++){
    double ref=double(init[i])+2.*double(float(x.cpu[(i/(H*4))*H+i%H]))/(1.+exp(-double(gate.cpu[i/H])));
    EQ(abs(ref-v.cpu[i])<2.e-6*(1.+abs(ref)),i);
  }
 },32,6);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int T:{1,2,3,4,5,8,12,16,24,32})for(int H:{1024,1536,2048,2560,3072,3584,4096,4608,5120,6144,7168,8192})for(bool alias:{false,true})run(H,T,alias);
}
