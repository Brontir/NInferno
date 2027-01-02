#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

using B = __nv_bfloat16;
using U = unsigned;
using size64 = std::int64_t;
std::mt19937 rng, order_rng;
unsigned seed;
int samples, sms;
cudaStream_t s;
#define CK(expr) do {cudaError_t e_ = (expr);if(e_ != cudaSuccess){fprintf(stderr,"L%d %s: %s\n",__LINE__,#expr,cudaGetErrorString(e_)); exit(2);}}while(0)
#define VALID(assertion) do{ if(!(assertion)){fprintf(stderr,"L%d failed: %s\n",__LINE__,#assertion);exit(5);}}while(0)
template<class T> struct Buf {
    T* p{};
    size_t n;
    explicit Buf(size_t count):n(count){
        CK(cudaMalloc(&p,(n+64)*sizeof(T)));
        CK(cudaMemset(p,0x5a,(n+64)*sizeof(T)));
    }
    ~Buf(){CK(cudaFree(p));}
    void up(const std::vector<T>& x) {
        VALID(x.size()==n);
        CK(cudaMemcpy(p,x.data(),sizeof(T)*n,cudaMemcpyHostToDevice));
    }
    std::vector<T> get()const{
        std::vector<T> y(n+64);
        CK(cudaMemcpy(y.data(),p,sizeof(T)*(n+64),cudaMemcpyDeviceToHost));
        auto* tail=reinterpret_cast<unsigned char*>(y.data()+n);
        for(int i=0;i<64*sizeof(T);++i)VALID(tail[i]==0x5a);
        y.resize(n);return y;
    }
    void reset(){CK(cudaMemset(p,0x5a,n*sizeof(T)));}
};
template<class T> std::vector<T> blank(size_t size){
    std::vector<T> v(size);memset(v.data(),0x5a,size*sizeof(T));return v;
}
template<class T> void compare(const std::vector<T>& x,const std::vector<T>& y){
    VALID(x.size()==y.size());
    if(!memcmp(x.data(),y.data(),x.size()*sizeof(T))) return;
    for(size_t i=0;i<x.size();++i)if(memcmp(x.data()+i,y.data()+i,sizeof(T))){
        fprintf(stderr,"mismatch at %zu/%zu\n",i,x.size());exit(3);}
}
template<class T> std::vector<T> vals(size_t n,float scale=0.25f){
    std::vector<T> x(n);
    for(auto& a:x) a=T((int(rng()%2049)-1024)*scale/1024.f);
    return x;
}
template<class L> void bench(const char* tag, int width,int batch,int heads,int arg,int kind,int repeats,L launch){
    CK(cudaDeviceSynchronize());
    for(int i=0;i<4;i++){launch(false);launch(true);}CK(cudaGetLastError());CK(cudaStreamSynchronize(s));
    cudaGraphExec_t graphs[2];
    for(int a=0;a<2;a++){
        CK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        for(int i=0;i<repeats;i++)launch(a);
        cudaGraph_t g;CK(cudaStreamEndCapture(s,&g));CK(cudaGraphInstantiate(graphs+a,g,0));CK(cudaGraphDestroy(g));
    }
    cudaEvent_t t[2];CK(cudaEventCreate(&t[0]));CK(cudaEventCreate(&t[1]));
    for(int a=0;a<2;a++)CK(cudaGraphLaunch(graphs[a],s));
    CK(cudaStreamSynchronize(s));
    for(int j=0;j<samples;j++){
        bool flip=order_rng()&1;
        double timing[2][2];int count[2]={};
        for(int i=0;i<4;i++){
            int arm=(i==0||i==3)?flip:!flip;
            CK(cudaEventRecord(t[0],s));CK(cudaGraphLaunch(graphs[arm],s));CK(cudaEventRecord(t[1],s));
            CK(cudaEventSynchronize(t[1]));float ms;CK(cudaEventElapsedTime(&ms,t[0],t[1]));
            timing[arm][count[arm]++]=ms*1000./repeats;
        }
        printf("%s,%u,%d,%d,%d,%d,%d,%d,%d,%d,%.7f,%.7f,%.7f,%.7f\n",
               tag,seed,width,batch,heads,arg,kind,repeats,j,int(flip),
               timing[0][0],timing[0][1],timing[1][0],timing[1][1]);
    }
    for(int a=0;a<2;a++){CK(cudaGraphExecDestroy(graphs[a]));CK(cudaEventDestroy(t[a]));}
    fflush(stdout);
}
template<class L,class V> void check(L launch,V valid){
    for(int a=0;a<2;a++){launch(a);CK(cudaGetLastError());CK(cudaStreamSynchronize(s));valid(a);}
}
void start(int argc,char** argv){
    seed=argc>=2?unsigned(std::stoul(argv[1])):152180;
    samples=argc>=3?atoi(argv[2]):9; VALID(samples>=1 && samples<=100);
    rng.seed(seed);order_rng.seed(seed^181818);
    CK(cudaStreamCreate(&s));cudaDeviceProp p;CK(cudaGetDeviceProperties(&p,0));sms=p.multiProcessorCount;
    fprintf(stderr,"device=%s, cc=%d%d, sms=%d, seed=%u, samples=%d\n",p.name,p.major,p.minor,sms,seed,samples);
    printf("tag,seed,width,batch,heads,arg,kind,reps,sample,baab,a1_us,a2_us,b1_us,b2_us\n");
}
