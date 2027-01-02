
#include "tim.cuh"
#include <stdexcept>
#define CUDA_CHECK CK
void measure(string key,string use,Jobs fs,int loops){
 cudaEvent_t a,b;CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
 vector<int> p(fs.size());iota(p.begin(),p.end(),0);
 auto timeone=[&](int i){
   fs[i].second();finish();
   CK(cudaEventRecord(a,ST));
   for(int j=0;j<loops;j++)fs[i].second();
   CK(cudaEventRecord(b,ST));CK(cudaEventSynchronize(b));float t;CK(cudaEventElapsedTime(&t,a,b));return 1000*t/loops;
 };
 for(int i:p)timeone(i);
 for(int j=0;j<ns;++j){
   shuffle(p.begin(),p.end(),rng);
   for(int side=0;side<2;side++){
     for(int i:p) printf("%s,%s,%d,%d,%d,%s,%.7f\n",key.c_str(),use.c_str(),seed,j,side,fs[i].first.c_str(),timeone(i));
     reverse(p.begin(),p.end());
   }
 }
 fflush(stdout);CK(cudaEventDestroy(a));CK(cudaEventDestroy(b));
}

namespace {
__global__ void bridge_inputs(int position, int x, int y, int z, int slot, int* at,
                              int* axes, int* count, int* destination) {
    *at = position;
    axes[0] = x;
    axes[1] = y;
    axes[2] = z;
    *count = 1;
    *destination = slot;
}
} // namespace

void qwen4_bridge_inputs(int position, const int* rope, int slot, int* at, int* axes,
                         int* count, int* destination, cudaStream_t stream) {
    bridge_inputs<<<1, 1, 0, stream>>>(position, rope[0], rope[1], rope[2], slot, at, axes,
                                      count, destination);
    CUDA_CHECK(cudaGetLastError());
}


#include <cstdint>

namespace ninferno::ops {

__global__ void set_i32_scalar_kernel(std::int32_t* destination, std::int32_t value) {
    destination[0] = value;
}

__global__ void add_i32_scalars_kernel(const std::int32_t* lhs, const std::int32_t* rhs,
                                       std::int32_t* destination) {
    destination[0] = lhs[0] + rhs[0];
}

__global__ void increment_i32_scalar_kernel(std::int32_t* scalar) { ++scalar[0]; }

__global__ void increment_i64_scalar_kernel(std::int64_t* scalar) { ++scalar[0]; }

__global__ void fill_i32_kernel(std::int32_t* destination, std::int64_t count, std::int32_t value) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        destination[i] = value;
    }
}

// One CTA: 16-byte words when both ends allow them, then the remaining bytes.
__global__ void copy_bytes_kernel(unsigned char* destination, const unsigned char* source,
                                  std::int64_t bytes, bool wide) {
    std::int64_t done = 0;
    if (wide) {
        const std::int64_t words = bytes / 16;
        auto* d                  = reinterpret_cast<uint4*>(destination);
        const auto* s            = reinterpret_cast<const uint4*>(source);
        for (std::int64_t i = threadIdx.x; i < words; i += blockDim.x) { d[i] = s[i]; }
        done = words * 16;
    }
    for (std::int64_t i = done + threadIdx.x; i < bytes; i += blockDim.x) {
        destination[i] = source[i];
    }
    // A host polling a later copy's flag (DFlashDecodeEgress::drafts_epoch) sees these bytes first.
    __threadfence_system();
}

} // namespace ninferno::ops

void trial(bool pinned,int n){
 int triple[3];int *hs=triple;
 if(pinned)CK(cudaMallocHost(&hs,3*sizeof(int)));
 for(int i=0;i<3;i++)hs[i]=rng()%510000;
 int pos=rng()%512000,slot=rng()%81;
 if(n%2==0)hs[0]=hs[1]=hs[2]=pos;
 Buf<int> out(40);
 vector<int>want(40,int(0xc1c1c1c1));want[0]=pos;copy(hs,hs+3,want.begin()+8);want[16]=1;want[24]=slot;
 for(int h:{0,1}){
 Jobs jobs={{"stock",[&]{
  ninferno::ops::set_i32_scalar_kernel<<<1,1,0,ST>>>(out.d,pos);CK(cudaGetLastError());
  CK(cudaMemcpyAsync(out.d+8,hs,3*sizeof(int),cudaMemcpyHostToDevice,ST));
  if(!h){ninferno::ops::set_i32_scalar_kernel<<<1,1,0,ST>>>(out.d+16,1);CK(cudaGetLastError());}
  ninferno::ops::set_i32_scalar_kernel<<<1,1,0,ST>>>(out.d+24,slot);CK(cudaGetLastError());
 }},{"packet",[&]{
  qwen4_bridge_inputs(pos,hs,slot,out.d,out.d+8,out.d+16,out.d+24,ST);
 }}};
 for(auto&job:jobs){out.clear();if(h&&job.first=="stock")ninferno::ops::set_i32_scalar_kernel<<<1,1,0,ST>>>(out.d+16,1);
 job.second();finish();out.get();EQ(want==out.cpu,n);}
 measure(string(h?"one-":"")+(pinned?"pin":"host"),to_string(n),jobs,72);
 }
 if(pinned)CK(cudaFreeHost(hs));
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int j=0;j<20;j++)for(bool p:{false,true})trial(p,j);
}
