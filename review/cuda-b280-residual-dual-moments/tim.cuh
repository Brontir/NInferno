#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <vector>
#include <array>
#include <algorithm>
#include <cmath>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <type_traits>
#include <functional>
#include <string>
#include <numeric>
using namespace std;
#define CK(x) do{auto err=(x);if(err!=cudaSuccess){fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(err));exit(2);}}while(0)
using bf=__nv_bfloat16; using b2=__nv_bfloat162; using U=uint32_t;
using fn=function<void()>;
struct Graph {
 cudaGraphExec_t exe{};
 Graph(fn f,int n){
    cudaGraph_t g;CK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    for(int j=0;j<n;++j)f();
    CK(cudaStreamEndCapture(stream,&g));CK(cudaGetLastError());
    CK(cudaGraphInstantiate(&exe,g,nullptr,nullptr,0)); CK(cudaGraphDestroy(g));
 }
 ~Graph(){CK(cudaGraphExecDestroy(exe));}
 static cudaStream_t stream;
};
cudaStream_t Graph::stream;
#define ST Graph::stream
int seed,ns;
mt19937 rng;
template<class T> struct Buf{
 vector<T> cpu;
 T* d;
 explicit Buf(size_t n):cpu(n){CK(cudaMalloc(&d,n*sizeof(T)));}
 void put(){CK(cudaMemcpyAsync(d,cpu.data(),cpu.size()*sizeof(T),cudaMemcpyHostToDevice,ST));CK(cudaStreamSynchronize(ST));}
 void get(){CK(cudaMemcpy(cpu.data(),d,cpu.size()*sizeof(T),cudaMemcpyDeviceToHost));}
 void clear(int c=193){CK(cudaMemsetAsync(d,c,cpu.size()*sizeof(T),ST));}
 void randomize(){auto p=(unsigned char*)cpu.data();for(size_t i=0;i<cpu.size()*sizeof(T);++i)p[i]=rng()&255;put();}
 void fillbf(){for(auto& x:cpu)x=__float2bfloat16((int(rng()%2049)-1024)/512.f);put();}
 ~Buf(){CK(cudaFree(d));}
};
void finish(){CK(cudaGetLastError());CK(cudaStreamSynchronize(ST));}
void check(bool eq,int line,long long i){if(!eq){fprintf(stderr,"oracle failed at %d item %lld\n",line,i);exit(3);}}
#define EQ(c,i) check((c),__LINE__,i)
using Jobs=vector<pair<string,fn>>;
void bench(string which,string use,Jobs fs,fn reset,fn verify,int steps=16,int iters=5){
 fprintf(stderr,"case %s %s\n",which.c_str(),use.c_str());
 vector<Graph*> gs;
 for(auto& p:fs){reset();p.second();finish();verify();gs.push_back(new Graph(p.second,steps));}
 cudaEvent_t a,b;CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
 vector<int> p(gs.size());iota(p.begin(),p.end(),0);
 auto timeone=[&](int i){
   CK(cudaGraphLaunch(gs[i]->exe,ST));
   CK(cudaEventRecord(a,ST));
   for(int j=0;j<iters;j++)CK(cudaGraphLaunch(gs[i]->exe,ST));
   CK(cudaEventRecord(b,ST));CK(cudaEventSynchronize(b));float t;CK(cudaEventElapsedTime(&t,a,b));return 1000*t/(steps*iters);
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
void start(int argc,char** argv){
 seed=argc>1?atoi(argv[1]):37;ns=argc>2?atoi(argv[2]):5;rng.seed(seed);CK(cudaStreamCreateWithFlags(&ST,cudaStreamNonBlocking));int sm=0;CK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,0));fprintf(stderr,"sms=%d\n",sm);printf("op,case,seed,pair,side,variant,us\n");
 Buf<U> warm(1<<20);for(int i=0;i<512;i++)warm.clear(i);finish();
}
