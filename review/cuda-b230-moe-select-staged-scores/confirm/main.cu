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
        d.features.pdl=p.major>=9;d.features.mma_tensor=p.major>=8||(p.major==7&&p.minor>=5);return d;
    }();
    return device;
}
DeviceFeatures build_features() noexcept {
    DeviceFeatures f{};f.mma_tensor=NINFERNO_BUILD_ARCH>=75;f.mma_bf16_native=NINFERNO_BUILD_ARCH>=80;f.pdl=NINFERNO_BUILD_ARCH>=90;return f;
}
}
namespace ninferno::ops::detail::moe::probe {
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
        return ninferno::ops::detail::moe::probe::run(std::stoi(argv[1]),std::stoi(argv[2]));
    }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}

namespace ninferno::ops::detail::moe::probe {
void trial(int E,int K,int T,int f,int mode,int ns,int seed,cudaStream_t s){
    std::mt19937 rng(seed+E*31+T+K);
    Buf<float> scores(E*T),bias(E),scale(E),weights(T*K+2*G);
    Buf<int> indices(T*K+2*G);
    std::vector<float> logits(E*T),b(E),c(E);
    for(int e=0;e<E;++e){
        b[e]=mode==1?.125f:float(int(rng()%2049)-1024)/4096;
        c[e]=float(int(rng()%2049)-1024)/1024;
    }
    for(int t=0;t<T;++t)for(int e=0;e<E;++e){
        float v=float(int(rng()%65537)-32768)/8192;
        if(mode==1)v=float((e+t)%13)*.25f;
        if(mode==2)v=std::bit_cast<float>(unsigned(rng()));
        if(mode==3)v=std::bit_cast<float>(0x3f800000u+unsigned(e+t));
        if(mode==4)v=std::numeric_limits<float>::quiet_NaN();
        if(mode==5)v*=200;
        logits[t*E+e]=v;
    }
    scores.fill(logits);bias.fill(b);scale.fill(c);
    SelectArgs a{};
    a.tokens=T;a.top_k=K;a.experts=E;a.logits=scores.p;
    a.ids=indices.p+G;a.weights=weights.p+G;a.routed_scale=1.5f;
    a.sigmoid=(f&1)!=0;a.selection_bias=(f&2)?bias.p:nullptr;
    a.expert_scale=(f&4)?scale.p:nullptr;a.renormalize=(f&8)==0;
    auto go=[&](char arm){
        if(arm=='A'||arm=='R')launch_select(a,s);
        else trial_select(a,s);
        CU(cudaGetLastError());
    };
    const std::string names="ARD";
    const auto tag=std::string(E>256&&K>=8&&T<=device_class().sms*2?"activeK":"controlK")+std::to_string(K)+"f"+std::to_string(f)+"m"+std::to_string(mode)+","+std::to_string(E)+","+std::to_string(T)+","+std::to_string(seed);
    std::vector<int> ref;
    std::vector<float> values;
    for(char arm:names){
        const unsigned mark=arm=='A'?0xa5:0x5a;
        indices.paint(mark,s);weights.paint(mark,s);
        go(arm);
        auto u=indices.get();auto w=weights.get();
        guard(u,mark);guard(w,mark);
        if(arm=='A'){
            ref=u;values=w;
        }else if(std::memcmp(ref.data()+G,u.data()+G,K*T*4)||std::memcmp(values.data()+G,w.data()+G,K*T*4)){
            throw std::runtime_error("bytes "+tag+" "+arm);
        }
        if(mode==1){
            std::vector<int> order(E);
            for(int t=0;t<T;++t){
                std::iota(order.begin(),order.end(),0);
                std::stable_sort(order.begin(),order.end(),[&](int i,int j){return logits[E*t+i]>logits[E*t+j];});
                for(int i=0;i<K;++i)need(order[i]==u[G+t*K+i],"oracle");
            }
        }
    }
    if(ns)race(names,ns,std::clamp(524288/(T*E),8,64),rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(int e:{256,257,320,384,448,480,512}){
        for(int k:{6,8,10,12,16,24,32}){
            for(int m:{1,2,3,4,5})for(int f:{0,1,6,7,8,15})trial(e,k,19,f,m,0,seed,s);
            const int limit=2*device_class().sms;
            for(int t:{17,35,71,limit-3,limit,limit+1})for(int f:{0,1,3,5,6,7,8,15})trial(e,k,t,f,0,ns,seed,s);
            if(e>=257&&k>=8)for(int m:{1,3,5})for(int f:{0,7})trial(e,k,47,f,m,ns,seed,s);
        }
    }
    CU(cudaStreamDestroy(s));
    std::fprintf(stderr,"PASS selection and weight bytes, independent CPU order, ties, NaN and guards.\n");
    return 0;
}
}
