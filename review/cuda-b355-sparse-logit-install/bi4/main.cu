#include "tim.cuh"
#include <chrono>
#include <span>
#include <stdexcept>
#define CUDA_CHECK CK
namespace ops{inline constexpr int kPromptTokenSeen=1<<30;}
struct LogitBias{int token=0;float bias=0;};
using TokenId=int;
struct BiasList {
 LogitBias items[256];
};
__global__ void write_bias(const __grid_constant__ BiasList list,int count,float* table){
 const int i=threadIdx.x;
 if(i>=count)return;
 const auto entry=list.items[i];
 // A later duplicate wins even across warps. Only the last occurrence writes the word.
 for(int j=count-1;j>i;--j)if(list.items[j].token==entry.token)return;
 table[entry.token]=entry.bias;
}
bool install_sparse_bias(float* table,int domain,std::span<const LogitBias> entries,cudaStream_t stream){
 if(domain<65536||entries.empty()||entries.size()>256)return false;
 BiasList list{};
 for(std::size_t i=0;i<entries.size();i++){
    if(entries[i].token<0||entries[i].token>=domain)throw std::invalid_argument("logit_bias token out of range");
    list.items[i]=entries[i];
 }
 CUDA_CHECK(cudaMemsetAsync(table,0,static_cast<std::size_t>(domain)*sizeof(float),stream));
 write_bias<<<1,256,0,stream>>>(list,static_cast<int>(entries.size()),table);
 CUDA_CHECK(cudaGetLastError());
 return true;
}
void wall(string which,string use,Jobs fs,fn reset,fn verify,int steps=16,int iters=5){
 fprintf(stderr,"case %s %s\n",which.c_str(),use.c_str());
 vector<Graph*> gs;
 for(auto& p:fs){reset();p.second();finish();verify();}
 cudaEvent_t a,b;CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
 vector<int> p(fs.size());iota(p.begin(),p.end(),0);
 auto timeone=[&](int i){
   fs[i].second();
   finish();
   auto begin=chrono::steady_clock::now();
   for(int j=0;j<iters;j++)fs[i].second();
   finish();
   return chrono::duration<double,micro>(chrono::steady_clock::now()-begin).count()/iters;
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

void test(int V,int n,int mode){
 using Out=float;
 Buf<Out> data(3*V);
 memset(data.cpu.data(),0xa5,data.cpu.size()*sizeof(Out));
 Out* table=data.d+V;
 vector<Out> host(V);
 vector<LogitBias> entries;
 for(int k=0;k<n;k++){
   int id=mode==0?int(rng()%V):mode==1?k%5:V-1;
   entries.push_back({id,k==n-1?-0.0f:float((k*17)%201-100)});
 }
 if(n==1)entries[0]={V-1,-100.f};
 auto fill=[&]{
   host.assign(V,Out{});
   for(auto p:entries)host[p.token]=p.bias;
 };
 fill();
 auto expected=data.cpu;
 copy_n(host.data(),V,expected.data()+V);
 auto reset=[&]{data.put();};
 auto validate=[&]{
   auto got=data.cpu;CK(cudaMemcpy(got.data(),data.d,got.size()*sizeof(Out),cudaMemcpyDeviceToHost));
   EQ(memcmp(got.data(),expected.data(),got.size()*sizeof(Out))==0,n);
 };
 fn upload=[&]{CK(cudaMemcpyAsync(table,host.data(),host.size()*sizeof(Out),cudaMemcpyHostToDevice,ST));};
 fn stock=[&]{fill();upload();};
 fn local=[&]{if(!install_sparse_bias(table,V,entries,ST))stock();};
 Jobs j={{"stock",stock},{"local",local}};
 string k=to_string(V)+"-"+to_string(n)+"-"+to_string(mode);
 wall("install",k,j,reset,validate,1,7);
 wall("prepared",k,{{"stock",upload},{"local",local}},reset,validate,1,5);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int v:{32768,65536,128256,151936,196608,248320,262144})for(int n:{1,4,31,32,63,128,255,256,257})for(int m:{0,1,2})test(v,n,m);
}
