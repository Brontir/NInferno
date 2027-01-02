#include "core/device.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#define CU(x) do {cudaError_t err=(x);if(err!=cudaSuccess)throw std::runtime_error(std::string(#x)+": "+cudaGetErrorString(err));} while(0)
#include "engine.cuh"
namespace ninferno {
void cuda_check(cudaError_t v,const char*,const char*,int){if(v!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(v));}
const DeviceClass* substituted_device_class() noexcept { return nullptr; }
const DeviceClass& current_device_class() {
    static const DeviceClass device=[](){
        cudaDeviceProp p{};CU(cudaGetDeviceProperties(&p,0));
        DeviceClass d{};d.major=p.major;d.minor=p.minor;d.sms=p.multiProcessorCount;
        d.features.mma_bf16_native=p.major>=8;d.features.pdl=p.major>=9;d.features.mma_tensor=p.major>=8||(p.major==7&&p.minor>=5);return d;
    }();
    return device;
}
DeviceFeatures build_features() noexcept {
    DeviceFeatures f{};f.mma_tensor=NINFERNO_BUILD_ARCH>=75;f.mma_bf16_native=NINFERNO_BUILD_ARCH>=80;f.pdl=NINFERNO_BUILD_ARCH>=90;return f;
}
}
namespace ninferno::ops::detail::gemma4::probe {
using BF=__nv_bfloat16;
void need(bool x,const char* why){if(!x)throw std::runtime_error(why);}
static cudaStream_t io;
template<class T>struct Buf{
    T*p{};size_t n;
    explicit Buf(size_t n):n(n){CU(cudaMalloc(&p,n*sizeof(T)));}
    ~Buf(){cudaFree(p);}
    void fill(const std::vector<T>&h){need(h.size()<=n,"overflow");CU(cudaMemcpyAsync(p,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice,io));CU(cudaStreamSynchronize(io));}
    void paint(int c,cudaStream_t s){CU(cudaMemsetAsync(p,c,n*sizeof(T),s));}
    auto get()const{std::vector<T>r(n);CU(cudaMemcpyAsync(r.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost,io));CU(cudaStreamSynchronize(io));return r;}
};
constexpr int G=64;
template<class T>void guard(const std::vector<T>& v,unsigned marker){
    const auto*bytes=reinterpret_cast<const uint8_t*>(v.data());
    for(size_t i=0;i<sizeof(T)*G;++i)
        need(bytes[i]==marker&&bytes[v.size()*sizeof(T)-1-i]==marker,"guard");
}
struct Arm{char name;cudaGraphExec_t exec{};};
template<class Launch,class Reset>
void race(const std::string& names, int ns, int batch, std::mt19937& rng, cudaStream_t s, const std::string& tag, Launch go, Reset reset) {
    std::vector<Arm> arms;
    for(char k:names){
        arms.push_back({k});
        auto& arm=arms.back();
        cudaGraph_t graph{};CU(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        for(int i=0;i<batch;i++) go(k);
        CU(cudaStreamEndCapture(s,&graph));size_t n=0;CU(cudaGraphGetNodes(graph,nullptr,&n));need(n==size_t(batch),"graph");
        CU(cudaGraphInstantiate(&arm.exec,graph,0));CU(cudaGraphDestroy(graph));
    }
    cudaEvent_t start{},stop{};CU(cudaEventCreate(&start));CU(cudaEventCreate(&stop));
    auto once=[&](const Arm& arm){
        reset();CU(cudaEventRecord(start,s));CU(cudaGraphLaunch(arm.exec,s));CU(cudaEventRecord(stop,s));
        CU(cudaEventSynchronize(stop));float ms;CU(cudaEventElapsedTime(&ms,start,stop));need(ms>0,"invalid time");return 1000.*ms/batch;
    };
    for(auto&arm:arms)once(arm);
    std::vector<int> sequence(arms.size()-1);
    std::iota(sequence.begin(),sequence.end(),1);std::shuffle(sequence.begin(),sequence.end(),rng);
    for(int j=0;j<ns;++j){
        for(int i:sequence){
            double a1,a2,b1,b2;
            if(j&1){b1=once(arms[i]);a1=once(arms[0]);a2=once(arms[0]);b2=once(arms[i]);}
            else{a1=once(arms[0]);b1=once(arms[i]);b2=once(arms[i]);a2=once(arms[0]);}
            std::printf("%s,%c,%d,%.8f,%.8f,%.8f,%.8f\n",tag.c_str(),arms[i].name,j,a1,b1,b2,a2);
        }
        std::rotate(sequence.begin(),sequence.begin()+1,sequence.end());
    }
    CU(cudaEventDestroy(start));CU(cudaEventDestroy(stop));
    for(auto&arm:arms)CU(cudaGraphExecDestroy(arm.exec));
    std::fflush(stdout);
}
std::vector<BF> input(size_t n,int ld,std::mt19937& rng,bool poison){
    std::vector<BF> h(n);
    for(size_t i=0;i<n;++i){
        if(!poison){float v=(int(rng()%2049)-1024)/2048.f;
            if(i%127==1)v=-0.f;
            if((i/32)%113==0)v=0.f;
            h[i]=__float2bfloat16_rn(v);continue;}
        unsigned short bits=static_cast<unsigned short>(i*30389+133);
        if(i/ld==0)bits=0x8000; if(i/ld==1)bits=0x7fff;
        std::memcpy(&h[i],&bits,2);
    }
    return h;
}
int run(int ns,int seed);
}
int main(int argc,char** argv){
    try{
        if(argc!=3)return 2;
        cudaDeviceProp p{};CU(cudaGetDeviceProperties(&p,0));
        std::fprintf(stderr,"%s sm%d%d sms %d\n",p.name,p.major,p.minor,p.multiProcessorCount);
        if(p.major*10+p.minor!=NINFERNO_BUILD_ARCH)return 3;
        return ninferno::ops::detail::gemma4::probe::run(std::stoi(argv[1]),std::stoi(argv[2]));
    }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}

namespace ninferno::ops::detail::gemma4::probe {
void trial(int t,int shape,int ns,int seed,cudaStream_t s,bool poison,bool rotate=false){
    using T=BF;
    std::mt19937 rng(seed+t+shape);
    int M=t*kTopK,N=t*kHidden;
    auto h=input(N*kTopK,kHidden,rng,poison);
    int copies=rotate?int((128LL*1024*1024-1)/(h.size()*2)+1):1;
    Buf<BF> x(h.size()*copies);x.fill(h);
    for(int i=1;i<copies;++i)CU(cudaMemcpyAsync(x.p+i*h.size(),x.p,h.size()*2,cudaMemcpyDeviceToDevice,s));
    std::vector<int> idx(M);std::vector<float> weight(M);
    std::vector<std::pair<int,int>> experts;
    for(int r=0;r<t;++r){
        int offset=shape==1?0:shape==2?int(rng()%12):int(rng()%128);
        for(int i=0;i<8;i++){
            int q=8*r+i;
            weight[q]=float(int(rng()%2049)-1024)/2048.f;
            experts.emplace_back((offset+3*i)%128,q);
        }
    }
    std::sort(experts.begin(),experts.end());
    for(int i=0;i<M;i++)idx[experts[i].second]=i;
    if(shape==0)std::shuffle(idx.begin(),idx.end(),rng);
    Buf<int> indices(M);indices.fill(idx);Buf<float> w(M);w.fill(weight);Buf<T> y(N+2*G);
    bool active=gather_strips(t);
    int turn=0;
    auto go=[&](char c){
        const BF* source=x.p+((turn++)%copies)*h.size();
        if(c=='A'||c=='R')reduce_kernel<<<t,kHidden/8,0,s>>>(source,indices.p,w.p,y.p+G);
        else launch_reduction(t,source,indices.p,w.p,y.p+G,s);
        CU(cudaGetLastError());
    };
    std::string tag=std::string(active?"active":"control")+(rotate?"DRAM":"Hot")+std::string(shape==0?"random":shape==1?"equal":shape==2?"skew":"spread")+","+std::to_string(kHidden)+","+std::to_string(t)+","+std::to_string(seed);
    const std::string names="ARD";
    std::vector<T> reference;
    for(char c:names){
        const unsigned mark=c=='A'?0xa5:0x5a;
        y.paint(mark,s);go(c);
        auto v=y.get();guard(v,mark);
        if(c=='A'){reference=std::move(v);continue;}
        if(std::memcmp(v.data()+G,reference.data()+G,N*sizeof(T)))throw std::runtime_error("device mismatch "+tag+" "+c);
    }
    if(!poison)for(int r=0;r<t;++r){
        if(r>=8&&r!=t-1&&r%113)continue;
        for(int j=0;j<kHidden;++j){
            float ref=0.f;
            for(int i=0;i<8;++i)ref=std::fma(weight[8*r+i],__bfloat162float(h[idx[8*r+i]*kHidden+j]),ref);
            T expected=__float2bfloat16_rn(ref);
            if(std::memcmp(&expected,&reference[G+r*kHidden+j],sizeof(T)))throw std::runtime_error("oracle "+tag);
        }
    }
    if(ns) race(names,ns,rotate?copies:std::clamp(4194304/N,2,64),rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(int shape=0;shape<4;++shape){
        for(int t:{1,3,33,65,191})trial(t,shape,0,seed,s,true);
        const int half=device_class().sms/2;
        for(int t:{1,2,4,7,9,12,16,17,19,21,24,27,29,31,32,33,38,40,43,47,51,55,61,64,69,75,80,89,96,109,128,157,256,512,1024})trial(t,shape,ns,seed,s,false);
        for(int t:{half-1,half,half+1})trial(t,shape,0,seed,s,false);
        if(shape==0)for(int t:{8,half,half+1,128,512})trial(t,shape,ns,seed,s,false,true);
    }
    CU(cudaStreamDestroy(s));std::fprintf(stderr,"PASS stock bytes, guards, arbitrary BF16, CPU rank-order FMA and destination checks.\n");return 0;
}
}
