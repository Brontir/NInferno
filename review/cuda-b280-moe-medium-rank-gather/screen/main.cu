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
void alternative(char c,const CombineArgs& a,cudaStream_t s){
    auto invoke=[&]<int K>(){
        if(c=='B')return launch_combine_k<K>(a,s);
        if(c=='C'){
            const dim3 grid((a.hidden/4+63)/64,a.tokens);
            CU(pdl::launch({grid,dim3(64),0,s},a.pdl!=0,false,combine_window_kernel<K>,a));return;
        }
        const dim3 grid((a.hidden/8+63)/64,a.tokens);
        CU(pdl::launch({grid,dim3(64),0,s},a.pdl!=0,false,contiguous_kernel<K>,a));
    };
    switch(a.top_k){
        case 6:return invoke.template operator()<6>();
        case 8:return invoke.template operator()<8>();
        case 10:return invoke.template operator()<10>();
        case 12:return invoke.template operator()<12>();
        case 16:return invoke.template operator()<16>();
        default:throw std::runtime_error("K");
    }
}
void trial(int h,int k,int t,int flags,int ns,int seed,cudaStream_t s,bool poison){
    const int N=t*h,M=t*k;
    std::mt19937 rng(seed+t+31*k+h);
    auto y=input(N*k,h,rng,poison),z=input(N,h,rng,poison),res=input(N+G*2,h,rng,poison);
    std::vector<BF> gate(t);
    for(int i=0;i<t;++i)gate[i]=__float2bfloat16_rn(i%2?32.f:0.f);
    std::vector<int> slots(M);
    std::iota(slots.begin(),slots.end(),0);
    std::shuffle(slots.begin(),slots.end(),rng);
    std::vector<float> weights(M);
    for(auto&x:weights)x=(int(rng()%2048)-1024)/2048.f;
    Buf<BF> values(y.size()),shared(N),output(N+2*G),backup(N+2*G),logits(t);
    Buf<int> idx(M);Buf<float> w(M);
    values.fill(y);shared.fill(z);backup.fill(res);logits.fill(gate);idx.fill(slots);w.fill(weights);
    CombineArgs a{};
    a.hidden=h;a.top_k=k;a.tokens=t;a.add_residual=flags&1;
    a.y=values.p;a.shared=flags>=2?shared.p:nullptr;a.shared_gate=flags>=4?logits.p:nullptr;
    a.out=output.p+G;a.slot_of=idx.p;a.weights=w.p;
    auto reset=[&](){CU(cudaMemcpyAsync(output.p,backup.p,(N+2*G)*2,cudaMemcpyDeviceToDevice,s));};
    auto go=[&](char c){
        if(c=='A'||c=='R')launch_combine(a,s);
        else alternative(c,a,s);
        CU(cudaGetLastError());
    };
    std::string tag="top"+std::to_string(k)+"f"+std::to_string(flags)+","+std::to_string(h)+","+std::to_string(t)+","+std::to_string(seed);
    const std::string names="ARBCD";
    std::vector<BF> ref;
    for(char c:names){
        reset();go(c);auto x=output.get();
        if(c=='A')ref=x;
        else if(std::memcmp(x.data(),ref.data(),x.size()*2))throw std::runtime_error("bytes "+tag+" "+c);
        need(!std::memcmp(x.data(),res.data(),G*2)&&!std::memcmp(x.data()+G+N,res.data()+G+N,G*2),"guard");
    }
    if(!poison)for(int i=0;i<N;++i){
        if(i>8192&&i%337&&i<N-1024)continue;
        float acc=0.f;
        for(int j=0;j<k;++j){
            const int a=i/h*k+j;
            acc=std::fma(weights[a],__bfloat162float(y[slots[a]*h+i%h]),acc);
        }
        if(flags>=2)acc=std::fma(flags>=4&&((i/h)%2==0)?.5f:1.f,__bfloat162float(z[i]),acc);
        if(flags&1)acc+=__bfloat162float(res[i+G]);
        auto target=__float2bfloat16_rn(acc);
        if(std::memcmp(&target,&ref[G+i],2))throw std::runtime_error("oracle "+tag);
    }
    if(ns)race(names,ns,std::clamp(12582912/(N*k),2,64),rng,s,tag,go,reset);
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(int k:{6,8,10,12,16}){
        for(int f:{0,1,2,3,4,5})for(bool p:{false,true})trial(1080,k,49,f,0,seed,s,p);
        for(int h:{768,1536,2048,2816,4096,6144})for(int ctas:{97,128,192,256,384,512,768,1024,1536,2048,4096,8192})for(int f:{0,5})
            trial(h,k,(ctas+(h+511)/512-1)/((h+511)/512),f,ns,seed,s,false);
    }
    CU(cudaStreamDestroy(s));
    std::fprintf(stderr,"PASS combine outputs, poison, guards, shuffled slots, sampled ordered CPU FMA.\n");
    return 0;
}
}
