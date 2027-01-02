#include "tim.cuh"
#include <chrono>
#include <span>
#include <stdexcept>
#define CUDA_CHECK CK
namespace ops{inline constexpr int kPromptTokenSeen=1<<30;}
struct LogitBias{int token=0;float bias=0;};
using TokenId=int;
struct TokenBlock {
 std::int32_t ids[768];
};
__global__ void add_seen(const __grid_constant__ TokenBlock batch,int n,int prompt,int domain,std::int32_t* counts){
 const int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i>=n)return;
 const int token=batch.ids[i];
 if(token<0||token>=domain)return;
 // The flag is disjoint from all counts through 4096, so these atomics commute.
 if(i<prompt)atomicOr(reinterpret_cast<unsigned int*>(counts+token),static_cast<unsigned int>(ops::kPromptTokenSeen));
 else atomicAdd(counts+token,1);
}
bool install_penalty_counts(std::int32_t* table,int domain,std::span<const TokenId> ids,
                            std::size_t prompt,cudaStream_t stream){
 if(domain<65536||ids.empty()||ids.size()>4096)return false;
 static_assert(ops::kPromptTokenSeen>4096);
 CUDA_CHECK(cudaMemsetAsync(table,0,static_cast<std::size_t>(domain)*sizeof(std::int32_t),stream));
 TokenBlock batch{};
 for(std::size_t b=0;b<ids.size();b+=768){
   const auto n=std::min<std::size_t>(ids.size()-b,768);
   std::copy_n(ids.data()+b,n,batch.ids);
   const int marked=prompt<=b?0:static_cast<int>(std::min(n,prompt-b));
   add_seen<<<static_cast<unsigned>((n+127)/128),128,0,stream>>>(batch,static_cast<int>(n),marked,domain,table);
   CUDA_CHECK(cudaGetLastError());
 }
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
 using Out=int;
 Buf<Out> data(3*V);
 memset(data.cpu.data(),0xa5,data.cpu.size()*sizeof(Out));
 Out* table=data.d+V;
 vector<Out> host(V);
 vector<TokenId> ids;
 for(int k=0;k<n;k++)ids.push_back(mode==1?V-1:mode==2?k%11:mode==3&&k%3==0?(k%2?V:-1):int(rng()%V));
 size_t prompt=mode==0?n:mode==1?n/3:mode==2?0:n/2;
 auto fill=[&]{
   host.assign(V,Out{});
   for(size_t i=0;i<ids.size();i++){if(ids[i]<0||ids[i]>=V)continue;if(i<prompt)host[ids[i]]=1<<30;else host[ids[i]]++;}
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
 fn local=[&]{if(!install_penalty_counts(table,V,ids,prompt,ST))stock();};
 Jobs j={{"stock",stock},{"local",local}};
 string k=to_string(V)+"-"+to_string(n)+"-"+to_string(mode);
 wall("install",k,j,reset,validate,1,7);
 wall("prepared",k,{{"stock",upload},{"local",local}},reset,validate,1,5);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int v:{32768,65536,128256,151936,196608,248320,262144})for(int n:{1,31,128,767,768,769,1535,2048,4095,4096,4097})for(int m:{0,1,2,3})test(v,n,m);
}
