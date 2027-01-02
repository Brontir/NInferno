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
namespace ninferno::ops::detail::sparse::probe {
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
        return ninferno::ops::detail::sparse::probe::run(std::stoi(argv[1]),std::stoi(argv[2]));
    }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}

namespace ninferno::ops::detail::sparse::probe {
void trial(int T,bool oracle,int ns,int seed,cudaStream_t s){
    int sms=device_class().sms;
    int nt=narrow_router(T,sms)?1:wide_router(T,sms)?3:2;
    std::mt19937 rng(seed+T);
    auto h=input(kHidden*T,kHidden,rng,false);
    auto w=input(kHidden*kRouterRows,kHidden,rng,false);
    if(oracle)for(auto* arr:{&h,&w})for(auto& u:*arr)u=__float2bfloat16_rn(float(int(rng()%9)-4)/16.f);
    Buf<BF> xx(h.size()),ww(w.size());Buf<float> out(T*kSparseMoeRouterScoreRows+2*G);
    xx.fill(h);ww.fill(w);
    auto go=[&](char c){
        const auto packet=[&]<int K,int D>(){
            packet_router<K,D><<<dim3(kRouterBlocks,(T+7)/8),32,0,s>>>(xx.p,ww.p,out.p+G,T);
        };
        if(c=='B')packet.template operator()<64,4>();
        else if(c=='C')packet.template operator()<64,8>();
        else if(c=='D')packet.template operator()<128,4>();
        else if(c=='V')packet.template operator()<128,6>();
        else if(nt==1)sparse_moe_prefill_router_mma_kernel<16,32,256><<<dim3(kRouterBlocks,(T+31)/32),128,0,s>>>(xx.p,ww.p,out.p+G,T);
        else if(nt==2)sparse_moe_prefill_router_mma_kernel<16,64,64><<<dim3(kRouterBlocks,(T+63)/64),256,0,s>>>(xx.p,ww.p,out.p+G,T);
        else sparse_moe_prefill_router_mma_kernel<96,64,64><<<dim3(kRouterWideBlocks,(T+63)/64),256,0,s>>>(xx.p,ww.p,out.p+G,T);
        CU(cudaGetLastError());
    };
    const std::string names="ARBCDV",tag="n"+std::to_string(nt)+",2048,"+std::to_string(T)+","+std::to_string(seed);
    std::vector<float> stock;
    for(char c:names){
        const unsigned mark=c=='A'?0xa5:0x5a;
        out.paint(mark,s);go(c);
        auto v=out.get();guard(v,mark);
        if(c=='A')stock=v;
        for(int t=0;t<T;t++){
            auto pos=G+t*kSparseMoeRouterScoreRows;
            if(std::memcmp(v.data()+pos,stock.data()+pos,kRouterRows*4))throw std::runtime_error("bytes "+tag+" arm "+c);
            for(int j=kRouterRows;j<kSparseMoeRouterScoreRows;j++)need(std::bit_cast<unsigned>(v[pos+j])==mark*0x01010101U,"row pad");
        }
    }
    if(oracle)for(int e=0;e<kRouterRows;e++)for(int t=0;t<T;t++){
        float y=0;
        for(int p=0;p<kHidden;p++)y+=__bfloat162float(h[t*kHidden+p])*__bfloat162float(w[e*kHidden+p]);
        need(y==stock[G+t*kSparseMoeRouterScoreRows+e],"reference");
    }
    if(ns) race(names,ns,16,rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(int t:{1,8,13,16,19,32,41})trial(t,true,0,seed,s);
    for(int t:{1,4,8,9,13,16,17,18,19,20,23,24,25,31,32,33,40,47,48,49,56,63,64,65,72,80,81,96,112,127,128,129,160,192,224,256,320,384,420,512})trial(t,false,ns,seed,s);
    CU(cudaStreamDestroy(s));std::fprintf(stderr,"PASS stock FP32 logits, dyadic CPU reference, row guards.\n");
    return 0;
}
}
