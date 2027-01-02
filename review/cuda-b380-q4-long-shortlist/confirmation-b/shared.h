#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>
#include <random>
#include <cstring>
#include <stdexcept>
#include <iostream>
using std::vector;
using std::string;
void ok(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
template <typename T>struct Buf{
    T*p;
    int n;
    explicit Buf(int n):n(n){ok(cudaMalloc((void**)&p,n*sizeof(T)));ok(cudaMemset(p,0x55,n*sizeof(T)));}
    explicit Buf(const vector<T>&v):Buf(v.size()){ok(cudaMemcpy(p,v.data(),n*sizeof(T),cudaMemcpyHostToDevice));}
    void upload(const vector<T>&v){ok(cudaMemcpy(p,v.data(),n*sizeof(T),cudaMemcpyHostToDevice));}
    vector<T> get(){vector<T>v(n);ok(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return v;}
    ~Buf(){cudaFree(p);}
};
struct Trial {
    cudaStream_t stream{};
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    cudaEvent_t a{},b{};
    Trial(){ok(cudaStreamCreate(&stream));ok(cudaEventCreate(&a));ok(cudaEventCreate(&b));}
    template<class F> void capture(F f){ok(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));for(int i=0;i<16;++i)f(stream);ok(cudaStreamEndCapture(stream,&graph));ok(cudaGraphInstantiate(&exec,graph,0));}
    template<class F> float run(F f,int loops,bool captured){
        ok(cudaEventRecord(a,stream));
        if(captured){for(int i=0;i<loops;++i)ok(cudaGraphLaunch(exec,stream));}
        else {for(int i=0;i<loops*16;++i)f(stream);}
        ok(cudaEventRecord(b,stream));ok(cudaEventSynchronize(b));
        float ms;ok(cudaEventElapsedTime(&ms,a,b));return ms*1000/(loops*16);
    }
    ~Trial(){if(exec)cudaGraphExecDestroy(exec);if(graph)cudaGraphDestroy(graph);cudaEventDestroy(a);cudaEventDestroy(b);cudaStreamDestroy(stream);}
};
float median(vector<float> v){sort(v.begin(),v.end());return v[v.size()/2];}
std::mt19937 gen,ord;
int rounds=7;
template<class A,class B> void bench(A a,B b,const string& k,int loops=3){
    Trial x,y;x.capture(a);y.capture(b);
    for(bool graph:{true,false}){
        auto one=[&](bool alt){
            return alt?y.run(b,loops,graph):x.run(a,loops,graph);
        };
        one(false);one(true);
        vector<float> old,now,pair;
        string samples;
        for(int i=0;i<rounds;i++){
            const bool flip=ord()&1;
            float ax=one(flip),bx=one(!flip),by=one(!flip),ay=one(flip);
            float aa=(ax+ay)/2,bb=(bx+by)/2;if(flip)std::swap(aa,bb);
            old.push_back(aa);now.push_back(bb);pair.push_back(aa/bb);
            samples+=(i?"|":"")+string(flip?"BAAB":"ABBA")+"/"+std::to_string(ax)+"/"+std::to_string(bx)+"/"+std::to_string(by)+"/"+std::to_string(ay);
        }
        printf("%s,%s,%.8f,%.8f,%.8f,%s\n",k.c_str(),graph?"graph":"eager",median(old),median(now),median(pair),samples.c_str());
        fflush(stdout);
    }
}
int init(int argc,char**argv){
    int seed=argc>=2?atoi(argv[1]):173;
    gen.seed(seed);ord.seed(seed+50001);rounds=argc>=3?atoi(argv[2]):5;
    cudaDeviceProp p{};ok(cudaGetDeviceProperties(&p,0));
    int version=0;ok(cudaRuntimeGetVersion(&version));
    fprintf(stderr,"GPU=%s SM=%d runtime=%d seed=%d rounds=%d\n",p.name,p.multiProcessorCount,version,seed,rounds);
    if(!strstr(p.name,"5090")||p.major!=12||p.minor!=0) throw std::runtime_error("requires 5090");
    return seed;
}
using bf=__nv_bfloat16;
using std::to_string;
void check(bool good,const string& m){if(!good)throw std::runtime_error(m);}
