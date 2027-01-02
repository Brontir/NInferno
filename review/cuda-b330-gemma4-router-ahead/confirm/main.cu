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
void trial(int T,bool oracle,int ns,int seed,cudaStream_t s){
    std::mt19937 rng(seed+T);
    auto h=input(kHidden*T,kHidden,rng,false);
    auto w=input(kHidden*kExperts,kHidden,rng,false);
    std::vector<float> f(kHidden);
    for(auto& u:f)u=oracle?1.00390625f:float(int(rng()%2049)-1024)/731.f;
    if(oracle)for(auto* arr:{&h,&w})for(auto& u:*arr)u=__float2bfloat16_rn(float(int(rng()%5)-2)/16.f);
    Buf<BF> xx(h.size()),ww(w.size());
    Buf<float> scales(kHidden),dots(2*T*kExperts+2*G),square(2*T+2*G);
    xx.fill(h);ww.fill(w);scales.fill(f);
    auto go=[&](char c){
        dim3 grid((T+15)/16,2,2);
        if(c=='D'){
            auto kernel=router_pipeline(T,2,device_class().sms)?router_mma_kernel<true>:router_mma_kernel<false>;
            kernel<<<grid,128,0,s>>>(xx.p,ww.p,scales.p,dots.p+G,square.p+G,T);
        }
        else stock_router<<<grid,128,0,s>>>(xx.p,ww.p,scales.p,dots.p+G,square.p+G,T);
        CU(cudaGetLastError());
    };
    const std::string names="ARD",tag=std::string(router_pipeline(T,2,device_class().sms)?"active":"control")+",2816,"+std::to_string(T)+","+std::to_string(seed);
    std::vector<float> stock,ref;
    for(char c:names){
        const unsigned mark=c=='A'?0xa5:0x5a;
        dots.paint(mark,s);square.paint(mark,s);go(c);
        auto v=dots.get(),q=square.get();guard(v,mark);guard(q,mark);
        if(c=='A'){stock=v;ref=q;}
        else if(std::memcmp(v.data()+G,stock.data()+G,2*T*kExperts*4)||std::memcmp(q.data()+G,ref.data()+G,2*T*4))throw std::runtime_error("bytes "+tag+" arm "+c);
    }
    if(oracle)for(int j=0;j<2;j++)for(int t=0;t<T;t++){
        int beg=j*kHidden/2,n=(j+1)*kHidden/2;
        float z=0;
        for(int p=beg;p<n;p++){
            auto val=__bfloat162float(h[t*kHidden+p]);z+=val*val;
        }
        need(z==ref[G+j*T+t],"square");
        for(int e=0;e<kExperts;e++){
            float y=0;
            for(int p=beg;p<n;p++)y+=__bfloat162float(h[t*kHidden+p])*f[p]*__bfloat162float(w[e*kHidden+p]);
            need(y==stock[G+(j*T+t)*kExperts+e],"dot");
        }
    }
    if(ns) race(names,ns,12,rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(int t:{1,8,13,16,19,32,41})trial(t,true,0,seed,s);
    int cap=16*(device_class().sms/4);
    std::vector<int> cases{1,2,4,7,8,9,13,15,16,17,20,23,24,31,32,33,40,47,48,49,56,63,64,65,72,80,81,96,112,127,128,129,160,192,224,256,320,384,420,512,768,1024,1536,2048,3072,4096};
    for(int t:{cap-17,cap-16,cap-15,cap-1,cap,cap+1,cap+16,cap+17})if(t>0)cases.push_back(t);
    std::sort(cases.begin(),cases.end());cases.erase(std::unique(cases.begin(),cases.end()),cases.end());
    for(int t:cases)trial(t,false,ns,seed,s);
    CU(cudaStreamDestroy(s));std::fprintf(stderr,"PASS stock FP32 logits and square partials, dyadic CPU reference, guards.\n");
    return 0;
}
}
