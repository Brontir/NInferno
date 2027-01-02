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
void trial(bool cluster,int k,int t,int ns,int seed,cudaStream_t s,int mode){
    std::mt19937 rng(seed+k+t);
    const int ldx=k+(mode?16:0),ldy=mode?3:1;
    Buf<BF> w(2*k),x(t*ldx),y(size_t(t)*ldy+2*G);
    auto h=input(w.n,k,rng,mode==2);auto host=input(x.n,ldx,rng,mode==2);
    if(mode==1){
        for(auto&v:h)v=__float2bfloat16_rn((int(rng()%33)-16)*0.03125f);
        for(auto&v:host)v=__float2bfloat16_rn((int(rng()%33)-16)*0.03125f);
    }
    w.fill(h);x.fill(host);CU(cudaStreamSynchronize(io));
    generic::GemmArgs a{};
    a.x=x.p;a.ldx=ldx;a.k=k;a.tokens=t;
    a.codes=reinterpret_cast<const uint8_t*>(w.p);a.row_begin=1;a.rows=1;
    a.out[0]=y.p+G;a.segment_end[0]=1;a.ld[0]=ldy;
    a.pdl_prefetch=mode==3;
    const dim3 grid(1,(t+7)/8);
    auto go=[&](char arm){
        const bool stock=arm=='A'||arm=='R'||t<=4;
        if(!cluster){
            if(stock)CU(pdl::launch({grid,dim3(32*kWarps),0,s},a.pdl_prefetch!=0,false,single_row_kernel,a));
            else launch_transposed<1,kTurns>(a,s);
        }
#ifndef NINFERNO_WITHOUT_NVFP4
        else {
            if(stock)launch_cluster_gate(a,s);
            else if(k<=kRankWidth)launch_transposed<kRanks,1>(a,s);
            else launch_transposed<kRanks,2>(a,s);
        }
#endif
        CU(cudaGetLastError());
    };
    const std::string names=t>4?"ARD":"ARF";
    std::vector<BF> ref;
    for(char arm:names){
        const unsigned marker=arm=='A'?0xa5:0x5a;
        y.paint(marker,s);go(arm);CU(cudaStreamSynchronize(s));
        auto out=y.get();
        guard(out,marker);
        for(int j=0;j<t;++j){
            int pos=G+j*ldy;
            for(int i=1;i<ldy;++i)need(__bfloat16_as_ushort(out[pos+i])==257*marker,"output stride");
            if(arm!='A'){
                if(__bfloat16_as_ushort(out[pos])!=__bfloat16_as_ushort(ref[pos])){
                    std::fprintf(stderr,"cluster=%d k=%d t=%d arm=%c token=%d mode=%d\n",cluster,k,t,arm,j,mode);
                    throw std::runtime_error("output");
                }
            }
            if(mode==1){
                double sum=0;
                for(int l=0;l<k;++l)sum+=double(__bfloat162float(h[k+l]))*__bfloat162float(host[j*ldx+l]);
                auto want=__float2bfloat16_rn(float(sum));
                need(__bfloat16_as_ushort(out[pos])==__bfloat16_as_ushort(want),"FP64 dot");
            }
        }
        if(arm=='A')ref=out;
    }
    need(!std::memcmp(x.get().data(),host.data(),x.n*2)&&!std::memcmp(w.get().data(),h.data(),w.n*2),"input");
    if(mode)return;
    std::string tag=(cluster?"DSM,":"CTA,")+std::to_string(k)+","+std::to_string(t)+","+std::to_string(seed);
    race(names,ns,64,rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(bool cluster:{false,true}){
#ifdef NINFERNO_WITHOUT_NVFP4
        if(cluster)continue;
#endif
        for(int k:{1024,1056,1248,1536,1696,1984,2048,2080,2304,2464,2816,3072,3424,4064,4096}){
            for(int t=5;t<=32;++t)trial(cluster,k,t,ns,seed,s,1);
            for(int t:{5,6,7,8,9,11,12,15,16,17,23,24,25,31,32}){
                if(device_class().major>=9)trial(cluster,k,t,ns,seed,s,3);
                trial(cluster,k,t,ns,seed,s,2);
                trial(cluster,k,t,ns,seed,s,0);
            }
        }
    }
    std::fprintf(stderr,"PASS same schedule bytes, FP64 dots, row offsets and odd strides.\n");
    CU(cudaStreamDestroy(s));return 0;
}
}
