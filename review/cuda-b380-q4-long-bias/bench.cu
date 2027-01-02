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

#include <cstring>
struct LogitBias{int token=0;float bias=0;};
struct BiasList {
    LogitBias items[256];
};

__global__ void write_bias(const __grid_constant__ BiasList list, int count, float* table) {
    const int i = threadIdx.x;
    if (i >= count) return;
    const auto entry = list.items[i];
    // A later duplicate wins even across warps. Only the last occurrence writes the word.
    for (int j = count - 1; j > i; --j)
        if (list.items[j].token == entry.token) return;
    table[entry.token] = entry.bias;
}

__global__ void sole_bias(LogitBias item, float* table) { table[item.token] = item.bias; }

__global__ void latest_index(const LogitBias* entries, int n, unsigned* winners) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) atomicMax(winners + entries[i].token, unsigned(i + 1));
}

__global__ void publish_bias(const LogitBias* entries, int domain, float* table) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= domain) return;
    const auto chosen = __float_as_uint(table[i]);
    if (chosen) table[i] = entries[chosen - 1].bias;
}
void stage_long_bias(float* table, int domain, std::span<const LogitBias> entries,
                     LogitBias* staging, cudaStream_t stream) {
    // In a leading run of duplicates, all but the last are dead. Their
    // token is checked with the survivor, including for a one-token list.
    while (entries.size() > 1 && entries[0].token == entries[1].token) entries = entries.subspan(1);
    for (const auto& item : entries) {
        if (item.token < 0 || item.token >= domain)
            throw std::invalid_argument("logit_bias token out of range");
    }
    if (entries.size() == 1) {
        CUDA_CHECK(cudaMemsetAsync(table, 0, std::size_t(domain) * sizeof(float), stream));
        sole_bias<<<1, 1, 0, stream>>>(entries[0], table);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(staging, entries.data(), entries.size_bytes(),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(table, 0, std::size_t(domain) * sizeof(float), stream));
    // Zero means no entry, with positive one-based indices otherwise. One exclusive owner
    // per token materializes its winning float after every contender has finished.
    latest_index<<<(entries.size() + 255) / 256, 256, 0, stream>>>(
        staging, int(entries.size()), reinterpret_cast<unsigned*>(table));
    CUDA_CHECK(cudaGetLastError());
    publish_bias<<<(std::size_t(domain) + 255) / 256, 256, 0, stream>>>(staging, domain, table);
    CUDA_CHECK(cudaGetLastError());
}

void test_case(int domain,int n,int mode){
 const bool active=domain>=65536&&n>256&&n<=domain/8;
 std::vector<LogitBias> entries(n);
 for(int j=0;j<n;++j){
  int token=mode==0?int(rng()%domain):mode==1?7:mode==2?int(rng()%319):
                 j%13==0?domain-1:j%29==0?0:j%4==0?7:j;
  float bias=j%7==0?-100.f:j%11==0?100.f:j%23==0?-0.f:j%4==0?0.f:float(int(rng()%18001)-9000)*0.01f;
  if(mode==4)token=(j<n/2||j==n-1)?15:int(rng()%domain);
  entries[j]={token,bias};
 }
 entries.back().bias=-0.0f;
 Mem<float>dest(3*domain); Mem<LogitBias>scratch(n+2);
 std::fill(dest.host.begin(),dest.host.end(),-7391.f);
 std::fill(scratch.host.begin(),scratch.host.end(),LogitBias{-4211,-9.f});
 scratch.put();
 auto wanted=dest.host;
 for(int i=0;i<domain;i++)wanted[domain+i]=0;
 for(auto item:entries)wanted[domain+item.token]=item.bias;
 float* table=dest.d+domain;
 std::vector<float> host(domain);
 auto upload=[&]{CUDA_CHECK(cudaMemcpyAsync(table,host.data(),host.size()*sizeof(float),cudaMemcpyHostToDevice,stream));};
 auto original=[&]{
    host.assign(domain,0);
    for(const auto&item:entries)host[item.token]=item.bias;
    upload();
 };
 auto alternative=[&]{stage_long_bias(table,domain,entries,scratch.d+1,stream);};
 auto ext=[&]{
    CUDA_CHECK(cudaMemsetAsync(table,0,std::size_t(domain)*sizeof(float),stream));
    BiasList list{};
    for(int start=0;start<n;start+=256){
       int count=std::min(n-start,256);
       for(int j=0;j<count;++j){
          const auto entry=entries[start+j];
          EXPECT(entry.token>=0 && entry.token<domain);
          list.items[j]=entry;
       }
       write_bias<<<1,256,0,stream>>>(list,count,table);
       CUDA_CHECK(cudaGetLastError());
    }
 };
 for(auto f:{fn(original),fn(upload),fn(ext),fn(alternative)}){
    dest.put();f();finish();EXPECT(!memcmp(dest.get().data(),wanted.data(),dest.bytes()));
 }
 auto tmp=scratch.get(); EXPECT(!memcmp(&tmp.front(),&scratch.host.front(),sizeof(LogitBias))&&!memcmp(&tmp.back(),&scratch.host.back(),sizeof(LogitBias)));
 int alive=0;while(alive+1<n&&entries[alive].token==entries[alive+1].token)++alive;
 if(alive+1<n)EXPECT(!memcmp(entries.data()+alive,tmp.data()+1,(n-alive)*sizeof(LogitBias)));
 run(active?"longbias":"outer",domain,n,mode,original,alternative,6);
 if(active){
    run("parameter",domain,n,mode,ext,alternative,3);
    run("prebuilt",domain,n,mode,upload,alternative,6);
 }
}
int main(){
 start();
 for(int domain:{248077,248320}){
    for(int n:{256,257,391,517,991,1653,2399,4096,6171,9137,15139,21793,domain/8-1,domain/8,domain/8+1})
       for(int id=0;id<5;id++)test_case(domain,n,id);
 }
 for(int n:{257,525,2873,8192}) for(int id=0;id<5;id++)test_case(65536,n,id);
 stop();
}
