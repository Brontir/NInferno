#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <random>
#include <vector>
#include <string>
#include <span>
#include <array>
#include <functional>
#include <stdexcept>
#define CUDA_CHECK(call) do{auto e_=(call);if(e_!=cudaSuccess){fprintf(stderr,"%s line %d %s\n",#call,__LINE__,cudaGetErrorString(e_));exit(2);}}while(0)
#define EXPECT(expr) do{if(!(expr)){fprintf(stderr,"%s line %d\n",#expr,__LINE__);exit(3);}}while(0)
using fn=std::function<void()>;
cudaStream_t stream{};
std::mt19937 rng;
int pairs=11;
int seed;
void start(){
 seed=getenv("PAIR_SEED")?std::atoi(getenv("PAIR_SEED")):3919;
 pairs=getenv("PAIR_ROUNDS")?std::atoi(getenv("PAIR_ROUNDS")):11;
 EXPECT(pairs>=3);
 rng.seed(seed);
 cudaDeviceProp p{}; CUDA_CHECK(cudaGetDeviceProperties(&p,0));
 fprintf(stderr,"%s, %d SMs, cuda runtime %d, seed %d, rounds %d\n",p.name,p.multiProcessorCount,CUDART_VERSION,seed,pairs);
 CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
 puts("mode,seed,rows,columns,case_id,pair,base_us,new_us,speedup");
}
void finish(){CUDA_CHECK(cudaStreamSynchronize(stream));}
void stop(){finish();CUDA_CHECK(cudaStreamDestroy(stream));}
void run(const char* label,int rows,int columns,int case_id,fn base,fn alt,int iters,bool graph=false){
 fn arms[2]={base,alt};
 cudaGraphExec_t exec[2]{};
 for(int i:{0,1}){
    for(int k=0;k<4;k++)arms[i]();
    finish();
    if(graph){
      cudaGraph_t g{};
      CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));arms[i]();
      CUDA_CHECK(cudaStreamEndCapture(stream,&g));
      CUDA_CHECK(cudaGraphInstantiate(exec+i,g,nullptr,nullptr,0));
      CUDA_CHECK(cudaGraphDestroy(g));
      arms[i]=[&,i]{CUDA_CHECK(cudaGraphLaunch(exec[i],stream));};
    }
 }
 for(int i:{0,1,1,0})for(int j=0;j<4;j++)arms[i]();
 finish();
 auto measure=[&](int i){
   using namespace std::chrono;
   const auto t=steady_clock::now();
   for(int k=0;k<iters;k++)arms[i]();
   finish();
   return duration<double,std::micro>(steady_clock::now()-t).count()/iters;
 };
 for(int k=0;k<pairs;k++){
   double duration[2]{};
   const int a=rng()%2;
   for(int i:{a,1-a,1-a,a})duration[i]+=measure(i)*0.5;
   printf("%s,%d,%d,%d,%d,%d,%.8f,%.8f,%.8f\n",label,seed,rows,columns,case_id,k,duration[0],duration[1],duration[0]/duration[1]);
 }
 if(graph)for(auto x:exec)CUDA_CHECK(cudaGraphExecDestroy(x));
 fflush(stdout);
}
template<typename T>struct Mem{
 T* d{};
 std::vector<T> host;
 Mem(int size):host(size){CUDA_CHECK(cudaMalloc(&d,bytes()));}
 std::size_t bytes()const{return host.size()*sizeof(T);}
 void put(){CUDA_CHECK(cudaMemcpyAsync(d,host.data(),bytes(),cudaMemcpyHostToDevice,stream));finish();}
 auto get(){std::vector<T> x(host.size());CUDA_CHECK(cudaMemcpyAsync(x.data(),d,bytes(),cudaMemcpyDeviceToHost,stream));finish();return x;}
 ~Mem(){CUDA_CHECK(cudaFree(d));}
};

using TokenId=std::int32_t;
namespace ops{inline constexpr int kPromptTokenSeen=1<<30;}
struct TokenBlock {
    std::int32_t ids[768];
};

__global__ void add_seen(const __grid_constant__ TokenBlock batch, int n, int prompt, int domain,
                         std::int32_t* counts) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const int token = batch.ids[i];
    if (token < 0 || token >= domain) return;
    // The flag is disjoint from all tested counts, so these atomics commute.
    if (i < prompt)
        atomicOr(reinterpret_cast<unsigned int*>(counts + token),
                 static_cast<unsigned int>(ops::kPromptTokenSeen));
    else
        atomicAdd(counts + token, 1);
}



bool install_penalty_counts(std::int32_t* table, int domain, std::span<const TokenId> ids,
                            std::size_t prompt, cudaStream_t stream) {
    if (domain < 65536 || ids.empty()) return false;
    static_assert(ops::kPromptTokenSeen > 4096);
    CUDA_CHECK(
        cudaMemsetAsync(table, 0, static_cast<std::size_t>(domain) * sizeof(std::int32_t), stream));
    TokenBlock batch{};
    for (std::size_t b = 0; b < ids.size(); b += 768) {
        const auto n = std::min<std::size_t>(ids.size() - b, 768);
        std::copy_n(ids.data() + b, n, batch.ids);
        const int marked = prompt <= b ? 0 : static_cast<int>(std::min(n, prompt - b));
        add_seen<<<static_cast<unsigned>((n + 127) / 128), 128, 0, stream>>>(
            batch, static_cast<int>(n), marked, domain, table);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

__global__ void mark_warp(const TokenId* ids, int n, int prompt, int domain, std::int32_t* table) {
    const int i     = blockDim.x * blockIdx.x + threadIdx.x;
    const int token = i < n ? ids[i] : -1;
    // NINFERNO-SPECIAL(arch:sm70): group all lanes with the same token before updating it.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const unsigned same    = __match_any_sync(0xffffffffu, token);
    const unsigned history = __ballot_sync(0xffffffffu, i < prompt);
    if (token < 0 || token >= domain || (threadIdx.x & 31) != unsigned(__ffs(same) - 1)) return;
    if (same & history)
        atomicOr(reinterpret_cast<unsigned int*>(table + token), unsigned(ops::kPromptTokenSeen));
    const int answers = __popc(same & ~history);
    if (answers) atomicAdd(table + token, answers);
#else
    if (token < 0 || token >= domain) return;
    if (i < prompt)
        atomicOr(reinterpret_cast<unsigned int*>(table + token), unsigned(ops::kPromptTokenSeen));
    else
        atomicAdd(table + token, 1);
#endif
}
void stage_penalty_counts(std::int32_t* table, int domain, std::span<const TokenId> ids,
                          std::size_t prompt, TokenId* staging, cudaStream_t stream) {
    CUDA_CHECK(
        cudaMemcpyAsync(staging, ids.data(), ids.size_bytes(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(table, 0, std::size_t(domain) * sizeof(std::int32_t), stream));
    mark_warp<<<(ids.size() + 255) / 256, 256, 0, stream>>>(staging, int(ids.size()), int(prompt),
                                                            domain, table);
    CUDA_CHECK(cudaGetLastError());
}

void test_case(int domain,int n,int mode){
 const bool active=domain>=65536&&n>4096&&n<=domain/4;
 const int marked=mode==0?n:mode==1?n/3+1:mode==2?0:n*3/4+5;
 std::vector<int>ids(n);
 for(int j=0;j<n;++j){
  int token=mode==0?int(rng()%domain):mode==1?7:mode==2?int(rng()%319):
                 j%13==0?-1:j%29==0?domain:j%4==0?0:int(rng()%65500);
  ids[j]=token;
 }
 Mem<int>dest(3*domain),scratch(n+2);
 std::fill(dest.host.begin(),dest.host.end(),-7391);
 std::fill(scratch.host.begin(),scratch.host.end(),-4211);
 scratch.put();
 auto wanted=dest.host;
 for(int i=0;i<domain;i++)wanted[domain+i]=0;
 for(int j=0;j<n;++j){
    if(ids[j]<0||ids[j]>=domain)continue;
    auto& x=wanted[domain+ids[j]];
    if(j<marked)x|=1<<30;
    else ++x;
 }
 int*table=dest.d+domain;
 std::vector<int> host(domain);
 auto upload=[&]{CUDA_CHECK(cudaMemcpyAsync(table,host.data(),host.size()*sizeof(int),cudaMemcpyHostToDevice,stream));};
 auto original=[&]{
    host.assign(domain,0);
    for(std::size_t j=0;j<ids.size();++j){
       if(ids[j]<0||std::size_t(ids[j])>=host.size())continue;
       auto& cell=host[ids[j]];
       if(j<std::size_t(marked))cell=ops::kPromptTokenSeen;
       else ++cell;
    }
    upload();
 };
 auto alternative=[&]{stage_penalty_counts(table,domain,ids,marked,scratch.d+1,stream);};
 auto ext=[&]{EXPECT(install_penalty_counts(table,domain,ids,marked,stream));};
 for(auto f:{fn(original),fn(upload),fn(ext),fn(alternative)}){
    dest.put();f();finish();EXPECT(dest.get()==wanted);
 }
 auto tmp=scratch.get(); EXPECT(tmp.front()==-4211&&tmp.back()==-4211);
 EXPECT(std::equal(ids.begin(),ids.end(),tmp.begin()+1));
 run(active?"long":"outer",domain,n,mode,original,alternative,6);
 if(active){
    run("parameter",domain,n,mode,ext,alternative,6);
    run("prebuilt",domain,n,mode,upload,alternative,6);
 }
}
int main(){
 start();
 for(int domain:{248077,248320}){
    for(int n:{4096,4097,4601,6143,7871,9923,13729,16384,21793,33107,47999,domain/4-1,domain/4,domain/4+1})
       for(int id=0;id<4;id++)test_case(domain,n,id);
 }
 for(int n:{4097,5513,8193,16384}) for(int id=0;id<4;id++)test_case(65536,n,id);
 stop();
}
