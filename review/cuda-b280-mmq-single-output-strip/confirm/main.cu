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
        DeviceClass d{};d.major=p.major;d.minor=p.minor;d.sms=p.multiProcessorCount;d.l2_bytes=p.l2CacheSize;
        d.features.mma_bf16_native=p.major>=8;d.features.pdl=p.major>=9;d.features.mma_tensor=p.major>=8||(p.major==7&&p.minor>=5);return d;
    }();
    return device;
}
DeviceFeatures build_features() noexcept {
    DeviceFeatures f{};f.mma_tensor=NINFERNO_BUILD_ARCH>=75;f.mma_bf16_native=NINFERNO_BUILD_ARCH>=80;f.pdl=NINFERNO_BUILD_ARCH>=90;return f;
}
}
namespace ninferno::ops::detail::generic::probe {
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
        return ninferno::ops::detail::generic::probe::run(std::stoi(argv[1]),std::stoi(argv[2]));
    }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}

namespace ninferno::ops::detail::generic::probe {
void trial(int k,int tokens,int mode,int ns,int seed,cudaStream_t s,bool poison){
    const int n=k*tokens;
    bool gated=mode>=3,residual=mode==1;
    const int ld=k*(1+int(gated));
    std::mt19937 rng(seed+k+tokens);
    auto h=input(n+2*G,k,rng,false);
    std::vector<float> p(ld*tokens);
    for(auto&v:p)v=poison?std::bit_cast<float>(unsigned(rng())):float(int(rng()%2049)-1024)/256.f;
    Buf<float> x(p.size());x.fill(p);Buf<BF> y(n+2*G);
    GemmArgs a{};a.rows=k;a.tokens=tokens;a.out[0]=y.p+G;a.ld[0]=k;a.segments=1;a.segment_end[0]=k;
    a.gelu_gate=mode==4;a.relu2=mode==2;
    const auto e=gated?Epilogue::SwiGlu:residual?Epilogue::AddResidual:Epilogue::Store;
    auto go=[&](char c){
        (c=='A'||c=='R'?base_epilogue:launch_mmq_epilogue)(e,a,x.p,ld,s);
        CU(cudaGetLastError());
    };
    const auto tag=std::string(compact_layout(e,a,ld)?"active":"control")+std::to_string(mode)+","+std::to_string(k)+","+std::to_string(tokens)+","+std::to_string(seed);
    const std::string names="ARD";
    std::vector<BF> ref;
    for(char c:names){
        const unsigned mark=c=='A'?0xa5:0x5a;
        y.paint(mark,s);
        if(residual)CU(cudaMemcpyAsync(y.p+G,h.data()+G,n*2,cudaMemcpyHostToDevice,s));
        go(c);auto b=y.get();guard(b,mark);
        if(c=='A')ref=b;
        else if(std::memcmp(ref.data()+G,b.data()+G,n*2))throw std::runtime_error("device mismatch "+tag+" "+c);
    }
    if(!poison) for(int r=0;r<tokens;++r){
        if(r>=8&&r!=tokens-1&&r%113)continue;
        for(int j=0;j<k;++j){
            double v=p[r*ld+j];
            if(mode==2)v=v>0?v*v:0;
            if(residual)v+=__bfloat162float(h[G+r*k+j]);
            if(gated)v=v*p[r*ld+j+k]/(1.+std::exp(mode==4?-1.5957691216057307*v*(1.+.044715*v*v):-v));
            float out=__bfloat162float(ref[G+r*k+j]);
            if(gated)need(std::abs(v-out)<0.004*std::abs(v)+1e-9,"gate");
            else need(out==__bfloat162float(__float2bfloat16_rn(float(v))),"oracle");
        }
    }
    if(ns) race(names,ns,std::clamp(8388608/n,2,64),rng,s,tag,go,[&](){if(residual)y.paint(0,s);});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(int mode=0;mode<5;++mode){
        for(int k:{128,1400,4224,16384}){trial(k,37,mode,0,seed,s,true);trial(k,13,mode,0,seed,s,false);}
        for(int k:{256,512,768,896,1024,1536,1792,2048,2560,3072,3584,4096,4608,5120,6144,8192,11008,12288,16384})
            for(int r:{1,8,11,16,17,25,32,33,48,64,96,128,256})trial(k,r,mode,ns,seed,s,false);
    }
    CU(cudaStreamDestroy(s));
    std::fprintf(stderr,"PASS stock bytes, guards, arbitrary float bits, independent CPU sampled tokens.\n");return 0;
}
}
