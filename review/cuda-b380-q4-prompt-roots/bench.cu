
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
struct PromptRoots {
    int length, origin, previous, older, slot, ngram;
    int *ids, *positions, *rope;
    int delta;
    int* publish;
    int *context, *home, *committed;
};

template<int N> struct PromptPacket {
    int words[N];
};

template<int N>
__global__ void stage_prompt(const __grid_constant__ PromptPacket<N> packet, PromptRoots a) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= a.length) return;
    if (t == 0) {
        *a.home = a.slot;
        *a.committed = a.length;
        if (a.publish) *a.publish=a.delta;
    }
    const int id = packet.words[t];
    a.ids[t] = id;
    a.positions[t] = t + a.origin;
    if (a.rope) a.rope[t] = t + a.origin + a.delta;
    int* row = a.context + t*a.ngram;
    row[0] = id;
    row[1] = t ? packet.words[t-1] : a.previous;
    if (a.ngram == 3) row[2] = t >= 2 ? packet.words[t-2] : t ? a.previous : a.older;
}

template<int N>
void enqueue_prompt(const int* source, PromptRoots a, cudaStream_t stream) {
    PromptPacket<N> packet{};
    std::copy_n(source,a.length,packet.words);
    stage_prompt<<<(a.length+255)/256,256,0,stream>>>(packet,a);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

void qwen4_stage_prompt(const int* source, int length, int origin, int previous, int older,
                        int slot, int ngram, int* ids, int* positions, int* rope,
                        int delta, int* publish, int* context, int* home, int* committed, cudaStream_t stream) {
    const PromptRoots a{length,origin,previous,older,slot,ngram,ids,positions,rope,delta,publish,context,home,committed};
    if (length<1 || length>768 || (ngram!=2 && ngram!=3)) throw std::invalid_argument("Qwen4 prompt packet shape");
    if (length <= 32) enqueue_prompt<32>(source,a,stream);
    else if (length <= 128) enqueue_prompt<128>(source,a,stream);
    else if (length <= 512) enqueue_prompt<512>(source,a,stream);
    else enqueue_prompt<768>(source,a,stream);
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

namespace {


__global__ void expand_ple(const int* tokens, int length, int ngram, int previous, int older,
                           int slot, int* context, int* home, int* committed) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t == 0) {
        *home      = slot;
        *committed = length;
    }
    if (t >= length) return;
    int* row = context + static_cast<std::size_t>(t) * ngram;
    row[0]   = tokens[t];
    row[1]   = t ? tokens[t - 1] : previous;
    if (ngram == 3) row[2] = t >= 2 ? tokens[t - 2] : t ? previous : older;
}

} // namespace

void launch_ple_inputs(const int* tokens, int length, int ngram, int previous, int older, int slot,
                       int* context, int* home, int* committed, cudaStream_t stream) {
    expand_ple<<<(static_cast<unsigned>(length) + 255) / 256, 256, 0, stream>>>(
        tokens, length, ngram, previous, older, slot, context, home, committed);
    CUDA_CHECK(cudaGetLastError());
}


void trial(bool pin,int n,int ng,bool plus,bool first){
 int*raw;
 if(pin){CK(cudaMallocHost(&raw,4*n));}else raw=new int[n];
 for(int i=0;i<n;++i)raw[i]=rng()%248077;
 int origin=n%3?rng()%450000:0,prev=origin?rng()%248077:-1,older=origin>1?rng()%248077:-1,slot=rng()%512;
 int stride=n+16; Buf<int> d(6*stride+32),delta(1);delta.cpu[0]=plus ? int(rng()%5)-8 : 0;delta.put();
 int*ids=d.d,*pos=ids+stride,*rope=pos+stride,*ct=rope+stride,*home=ct+3*stride,*count=home+16;
 vector<int>want(d.cpu.size(),int(0xc1c1c1c1));
 want[home-ids]=slot;want[count-ids]=n;
 for(int i=0;i<n;i++){
  want[i]=raw[i];want[stride+i]=origin+i;if(plus)want[2*stride+i]=origin+i+delta.cpu[0];
  for(int j=0;j<ng;j++)want[3*stride+i*ng+j]=i>=j?raw[i-j]:(i-j==-1?prev:older);
 }
 Jobs jobs={{"stock",[&]{
  if(first){ninferno::ops::set_i32_scalar_kernel<<<1,1,0,ST>>>(delta.d,delta.cpu[0]);CK(cudaGetLastError());}
  CK(cudaMemcpyAsync(ids,raw,4*n,cudaMemcpyHostToDevice,ST));
  ninferno::ops::fill_i32_positions_kernel<<<(n+255)/256,256,0,ST>>>(pos,n,origin);CK(cudaGetLastError());
  if(plus){ninferno::ops::offset_i32_positions_kernel<<<(n+255)/256,256,0,ST>>>(pos,delta.d,rope,n);CK(cudaGetLastError());}
  launch_ple_inputs(ids,n,ng,prev,older,slot,ct,home,count,ST);
 }},{"submit",[&]{
  qwen4_stage_prompt(raw,n,origin,prev,older,slot,ng,ids,pos,plus?rope:nullptr,delta.cpu[0],first?delta.d:nullptr,ct,home,count,ST);
 }}};
 for(auto&job:jobs){d.clear();if(first)delta.clear();job.second();finish();d.get();int value=delta.cpu[0];delta.get();EQ(delta.cpu[0]==value,n);EQ(want==d.cpu,n);}
 measure(string(first?"first-":"later-")+(pin?"pin":"host")+to_string(ng)+(plus?"d":""),to_string(n),jobs,60);
 if(pin)CK(cudaFreeHost(raw));else delete[]raw;
}
int main(int argc,char**argv){
 start(argc,argv);
 for(bool first:{true,false})for(bool pin:{false,true})for(int g:{3,2})for(bool plus:{false,true})
 for(int n:{1,2,3,7,16,31,32,33,48,64,100,127,128,129,160,192,255,256,257,384,511,512,513,640,767,768})trial(pin,n,g,plus,first);
}
