#include "tim.cuh"
#define CUDA_CHECK CK
#include <stdexcept>


// Implements: include/ninferno/ops/finite_check.h
// Match: contiguous 16-bit (BF16/FP16) or 32-bit (FP32) values [H,C,R].
// Algorithm assumptions: one CTA scans one column of one row; a non-finite value has an
// all-ones exponent, so the test is a mask compare on the raw bits for every float format.

#include <cuda/atomic>
#include <cstdint>

namespace ninferno::ops {

inline constexpr int kFiniteCheckBlock = 256;

// More than one CTA can flag a row. A relaxed device-scope store
// does not read the mapped word. The caller observes it after stream sync.
__device__ __forceinline__ void flag_nonfinite(std::uint32_t& word) {
    cuda::atomic_ref<std::uint32_t, cuda::thread_scope_device>(word).store(
        1U, cuda::memory_order_relaxed);
}

template <typename Bits>
__global__ void finite_check_kernel(const Bits* __restrict__ values, std::int32_t hidden,
                                    std::int32_t columns, Bits exponent_mask,
                                    const std::int32_t* __restrict__ valid_columns,
                                    std::uint32_t* status) {
    const int column = static_cast<int>(blockIdx.x);
    const int row    = static_cast<int>(blockIdx.y);
    if (valid_columns != nullptr && column >= valid_columns[row]) { return; }
    const Bits* base = values + (static_cast<std::int64_t>(row) * columns + column) * hidden;
    int bad          = 0;
    for (int h = static_cast<int>(threadIdx.x); h < hidden; h += blockDim.x) {
        bad |= (base[h] & exponent_mask) == exponent_mask;
    }
    if (__syncthreads_or(bad) && threadIdx.x == 0) { flag_nonfinite(status[row]); }
}

// Cover one feature tile per CTA. All writers still publish the same
// sticky 1, including when status is mapped host memory.
inline constexpr unsigned kFiniteItems = 4;

template <typename Bits>
__global__ void finite_four_kernel(const Bits* __restrict__ values, std::int32_t hidden,
                                   std::int32_t columns, Bits exponent_mask,
                                   const std::int32_t* __restrict__ valid_columns,
                                   std::uint32_t* status) {
    const int column = blockIdx.y;
    const int row    = blockIdx.z;
    if (valid_columns != nullptr && column >= valid_columns[row]) { return; }
    const Bits* base = values + (static_cast<std::int64_t>(row) * columns + column) * hidden;
    bool bad         = false;
#pragma unroll
    for (unsigned j = 0; j < kFiniteItems; ++j) {
        const unsigned h = (blockIdx.x * kFiniteItems + j) * blockDim.x + threadIdx.x;
        bad |= h < static_cast<unsigned>(hidden) && (base[h] & exponent_mask) == exponent_mask;
    }
    if (__any_sync(0xffffffffu, bad) && (threadIdx.x & 31) == 0) { flag_nonfinite(status[row]); }
}

} // namespace ninferno::ops

namespace ops=ninferno::ops;
struct Continuations {
 struct Column {const void* from;void* to;};
 Column columns[24];
};
__global__ void store_and_check(const __grid_constant__ Continuations columns,
    int saved,int width,const unsigned short* last,unsigned* status){
 const int row=blockIdx.y;
 const unsigned base=blockIdx.x*blockDim.x*4+threadIdx.x;
 if(row<saved){
   const auto& col=columns.columns[row];
   const auto* src=static_cast<const unsigned short*>(col.from);
   auto* dst=static_cast<unsigned short*>(col.to);
#pragma unroll
   for(unsigned j=0;j<4;++j){
     const unsigned i=base+j*blockDim.x;
     if(i<static_cast<unsigned>(width))dst[i]=src[i];
   }
   return;
 }
 const int request=row-saved;
 const auto* hidden=last+static_cast<std::size_t>(request)*width;
 bool bad=false;
#pragma unroll
 for(unsigned j=0;j<4;++j){
    const unsigned i=base+j*blockDim.x;
    bad|=i<static_cast<unsigned>(width)&&(hidden[i]&0x7f80u)==0x7f80u;
 }
 if(__any_sync(0xffffffffu,bad)&&(threadIdx.x&31)==0)ops::flag_nonfinite(status[request]);
}
void retain_prefill(const Continuations& columns,int saved,int width,const void* last,int taken,
                    unsigned* status,cudaStream_t stream){
 if(saved<1||saved>24||taken<0||taken>saved||width<=0||
   (taken&&(!last||!status)))throw std::invalid_argument("invalid joint prefill outputs");
 const dim3 grid((static_cast<unsigned>(width)+1023)/1024,saved+taken);
 store_and_check<<<grid,256,0,stream>>>(columns,saved,width,static_cast<const unsigned short*>(last),status);
 CUDA_CHECK(cudaGetLastError());
}
void eager(string which,string use,Jobs fs,fn reset,fn verify,int steps=16,int iters=5){
 fprintf(stderr,"case %s %s\n",which.c_str(),use.c_str());
 vector<Graph*> gs;
 for(auto& p:fs){reset();p.second();finish();verify();}
 cudaEvent_t a,b;CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
 vector<int> p(fs.size());iota(p.begin(),p.end(),0);
 auto timeone=[&](int i){
   fs[i].second();
   CK(cudaEventRecord(a,ST));
   for(int j=0;j<iters;j++)fs[i].second();
   CK(cudaEventRecord(b,ST));CK(cudaEventSynchronize(b));float t;CK(cudaEventElapsedTime(&t,a,b));return 1000*t/iters;
 };
 for(int i:p)timeone(i);
 for(int j=0;j<ns;++j){
   shuffle(p.begin(),p.end(),rng);
   for(int side=0;side<2;side++){
     for(int i:p) printf("%s,%s,%d,%d,%d,%s,%.7f\n",which.c_str(),use.c_str(),seed,j,side,fs[i].first.c_str(),timeone(i));
     reverse(p.begin(),p.end());
   }
 }
 fflush(stdout);for(auto g:gs)delete g;CK(cudaEventDestroy(a));CK(cudaEventDestroy(b));
}

void test(int H,int B,int mode,int take){
 int n=B;
 if(mode==1)n+=B;
 if(mode==2)n+=min(B,4)*2;
 Buf<unsigned short> source((H+48)*n),out((H+32)*n),logits(H*B);
 for(auto& x:source.cpu)x=rng();
 for(auto& x:logits.cpu)x=rng()&0xff7f;
 for(auto& x:out.cpu)x=0x5eed;
 vector<int> perm(n);iota(perm.begin(),perm.end(),0);shuffle(perm.begin(),perm.end(),rng);
 auto want=out.cpu;
 for(int k=0;k<n;k++)copy_n(source.cpu.data()+k*(H+48),H,want.data()+perm[k]*(H+32));
 unsigned *host=nullptr,*status=nullptr;
 CK(cudaHostAlloc(&host,10*4,cudaHostAllocMapped|cudaHostAllocPortable));
 CK(cudaHostGetDevicePointer(&status,host,0));
 vector<unsigned> expected(10);
 auto reset=[&]{fill(host,host+10,0u);out.put();};
 auto validate=[&]{
    auto got=out.cpu;CK(cudaMemcpy(got.data(),out.d,got.size()*2,cudaMemcpyDeviceToHost));EQ(got==want,H);
    EQ(equal(expected.begin(),expected.end(),host),n);
 };
 auto finite=[&]{
  if(!take)return;
  if(H>=2048)ops::finite_four_kernel<<<dim3((H+1023)/1024,1,take),256,0,ST>>>(logits.d,H,1,(unsigned short)0x7f80,nullptr,status);
  else ops::finite_check_kernel<<<dim3(1,take),256,0,ST>>>(logits.d,H,1,(unsigned short)0x7f80,nullptr,status);
  CK(cudaGetLastError());
 };
 fn stock=[&]{
  for(int k=0;k<n;k++)CK(cudaMemcpyAsync(out.d+perm[k]*(H+32),source.d+k*(H+48),H*2,cudaMemcpyDeviceToDevice,ST));
  finite();
 };
 fn grid=[&]{
  Continuations c{};
  for(int k=0;k<n;k++)c.columns[k]={source.d+k*(H+48),out.d+perm[k]*(H+32)};
  retain_prefill(c,n,H,take?logits.d:nullptr,take,take?status:nullptr,ST);
 };
 source.put();
 auto clean=logits.cpu;
 for(int i=0;i<B;i+=2){
    logits.cpu[(i+1)*H-1]=(i&2)?0xffff:0x7f80;
    logits.cpu[i*H]=0xff80;
    if(i<take)expected[i]=1;
 }
 logits.put();for(auto& f:{stock,grid}){reset();f();finish();validate();}
 logits.cpu=clean;logits.put();fill(expected.begin(),expected.end(),0u);
 string key=to_string(H)+"-"+to_string(B)+"-"+to_string(mode)+"-"+to_string(take);
 eager("retain",key,{{"stock",stock},{"grid",grid}},reset,validate,1,16);
 CK(cudaFreeHost(host));
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int h:{1024,1536,2048,2560,3072,3584,4096,5120,6144,8192})for(int b:{2,3,4,5,6,7,8})for(int m:{0,1,2})for(int t:{0,b/2,b})test(h,b,m,t);
}
