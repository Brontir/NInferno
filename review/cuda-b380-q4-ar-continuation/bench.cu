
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
__global__ void draft_positions(int first, int steps, const int* delta, int* cursor,
                                int* cache, int* rope) {
    const int t = threadIdx.x;
    if (t == 0) *cursor = first+steps;
    if (t >= steps) return;
    cache[t] = first+t;
    rope[t] = first+t+*delta;
}
} // namespace
void qwen4_draft_positions(int first,int steps,const int* delta,int* cursor,
                           int* cache,int* rope,cudaStream_t stream) {
    if (steps<1 || steps>32) throw std::invalid_argument("Qwen4 AR position run");
    draft_positions<<<1,32,0,stream>>>(first,steps,delta,cursor,cache,rope);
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


#include <cstdint>

namespace ninferno::ops {

__global__ void fill_i32_positions_kernel(std::int32_t* positions, std::int32_t count,
                                          std::int32_t start) {
    const std::int32_t i = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) { positions[i] = start + i; }
}

__global__ void offset_i32_positions_kernel(const std::int32_t* source, const std::int32_t* delta,
                                            std::int32_t* destination, std::int32_t count) {
    const std::int32_t i = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) { destination[i] = source[i] + delta[0]; }
}

__global__ void feed_sampled_tokens_kernel(const std::int32_t* sampled, std::int32_t* record,
                                           std::int32_t* tokens, std::int32_t* cache_positions,
                                           std::int32_t* rope_positions, std::int32_t count) {
    const std::int32_t i = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) {
        const std::int32_t token = sampled[i];
        record[i]                = token;
        tokens[i]                = token;
        cache_positions[i] += 1;
        rope_positions[i] += 1;
    }
}

__global__ void offset_i32_immediate_kernel(const int* source, int delta, int* destination,
                                            int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) destination[i] = source[i] + delta;
}

} // namespace ninferno::ops

using namespace ninferno::ops;
__global__ void use(const unsigned short*last,unsigned short*next,const int *at,const int *rope,int n){
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i<n)next[i]=static_cast<unsigned short>(last[i]*17u+i+*at-3*(*rope));
}
void run(int depth,int base,int delta) {
 const int words=8192, steps=depth-1;
 Buf<unsigned short> carry(words+32),tmp(words);
 Buf<int> out(100),off(1);off.cpu[0]=delta;off.put();
 vector<unsigned short> raw(words+32);for(auto& x:raw)x=rng();
 int*cursor=out.d,*pos=cursor+32,*rope=pos+32;
 for(int test:{0,1,2}) {
   Jobs jobs={{"stock",[&]{
    set_i32_scalar_kernel<<<1,1,0,ST>>>(cursor,base);CK(cudaGetLastError());
    for(int i=0;i<steps;i++){
     offset_i32_positions_kernel<<<1,256,0,ST>>>(cursor,off.d,rope,1);CK(cudaGetLastError());
     if(test==1){use<<<32,256,0,ST>>>(carry.d,tmp.d,cursor,rope,words);CK(cudaGetLastError());}
     if(test!=2)CK(cudaMemcpyAsync(carry.d,tmp.d,2*words,cudaMemcpyDeviceToDevice,ST));
     increment_i32_scalar_kernel<<<1,1,0,ST>>>(cursor);CK(cudaGetLastError());
    }
   }},{"run",[&]{
     qwen4_draft_positions(base,steps,off.d,cursor,pos,rope,ST);
     if(test==1)for(int i=0;i<steps;i++){use<<<32,256,0,ST>>>(carry.d,carry.d,pos+i,rope+i,words);CK(cudaGetLastError());}
   }}};
   auto ht=raw;
   if(test==1)for(int i=0;i<steps;i++)for(int x=0;x<words;x++)ht[x]=static_cast<unsigned short>(ht[x]*17u+x+base+i-3*(base+i+delta));
   for(auto&job:jobs){
    out.clear();carry.cpu=raw;carry.put();copy_n(raw.begin(),words,tmp.cpu.begin());tmp.put();
    job.second();finish();out.get();carry.get();
    vector<int> want(100,int(0xc1c1c1c1));want[0]=base+steps;
    if(job.first=="stock")want[64]=base+steps-1+delta;
    else for(int i=0;i<steps;i++){want[32+i]=base+i;want[64+i]=base+i+delta;}
    EQ(want==out.cpu,depth);EQ(ht==carry.cpu,depth);
   }
   measure(test==0?"handoff":test==1?"carry":"resident",to_string(depth)+"_"+to_string(base)+"_"+to_string(delta),jobs,24);
 }
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int n=2;n<=15;n++)for(int d:{0,-71,31})run(n,1000+rng()%450000,d);
}
