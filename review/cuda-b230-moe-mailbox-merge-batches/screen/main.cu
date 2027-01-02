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
void trial(int k,int tokens,int mode,int shift,int ns,int seed,cudaStream_t s,void* host,void* map){
    const int count=k*tokens;
    std::mt19937 rng(seed+k+tokens);
    size_t off=4096+4*(shift==1);
    auto* box=static_cast<host_moe::Mailbox*>(host);
    auto* values=reinterpret_cast<float*>(static_cast<char*>(host)+off);
    box->done=175;
    for(int i=0;i<count;++i)values[i]=mode==2?std::bit_cast<float>(unsigned(rng())):float(int(rng()%2049)-1024)/2048.f;
    Buf<unsigned> state(2);
    state.fill({175U,mode==1?0U:175U});
    auto data=input(count+2*G+8,k,rng,mode==2);
    Buf<BF> out(data.size()),backup(data.size());
    backup.fill(data);
    auto reset=[&](){CU(cudaMemcpyAsync(out.p,backup.p,out.n*2,cudaMemcpyDeviceToDevice,s));};
    auto* dst=reinterpret_cast<uint16_t*>(out.p+G+(shift==2));
    const auto go=[&](char c){
        const int cap=8192/kSumsPerBlock;
        const int needed=(count+kSumsPerBlock-1)/kSumsPerBlock;
        int grid=std::min(cap,needed);
        if(c=='A'||c=='R'||count%4||shift)cpu_merge_kernel<<<grid,kMergeThreads,0,s>>>(map,off,state.p,dst,count);
        else if(c=='B')packet_merge<1><<<grid,kMergeThreads,0,s>>>(map,off,state.p,dst,count);
        else if(c=='D')packet_merge<2><<<std::min(cap/2,needed),kMergeThreads,0,s>>>(map,off,state.p,dst,count);
        else packet_merge<4><<<std::min(cap/4,needed),kMergeThreads,0,s>>>(map,off,state.p,dst,count);
        CU(cudaGetLastError());
    };
    const std::string names="ARBDV";
    std::vector<BF> ref;
    for(char c:names){
        reset();go(c);auto h=out.get();
        if(c=='A')ref=h;
        else need(!std::memcmp(h.data(),ref.data(),2*out.n),"merged bytes");
        for(int i=0;i<int(out.n);++i){
            const int j=i-G-(shift==2);
            if(j<0||j>=count||mode==1){need(!std::memcmp(&data[i],&h[i],2),"guard");continue;}
            if(mode==2)continue;
            BF expected=__float2bfloat16_rn(__bfloat162float(data[i])+values[j]);
            need(!std::memcmp(&expected,&h[i],2),"CPU sum");
        }
    }
    const auto tag=std::string(mode?"idle":"merge")+","+std::to_string(k)+","+std::to_string(tokens)+","+std::to_string(seed);
    if(ns)race(names,ns,16,rng,s,tag,go,reset);
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    void* host,*mapped;
    CU(cudaHostAlloc(&host,1024*1024,cudaHostAllocMapped));CU(cudaHostGetDevicePointer(&mapped,host,0));
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(int k:{1,8,7,1023,1024,2688,7168})for(int shift:{0,1,2})for(int t:{1,3,16})for(int m:{0,1,2})
        trial(k,t,m,shift,0,seed,s,host,mapped);
    for(int k:{768,1024,1536,2048,2560,2816,3072,3584,3840,4096,5120,6144,7168,8192})for(int t:{1,2,3,4,5,8,9,12,16}){
        trial(k,t,0,0,ns,seed,s,host,mapped);
        if(t==1||t==16)trial(k,t,1,0,ns,seed,s,host,mapped);
    }
    CU(cudaFreeHost(host));CU(cudaStreamDestroy(s));
    std::fprintf(stderr,"PASS mapped CPU sum, misalignment, poisoned values, no-worker and guards.\n");
    return 0;
}
}
