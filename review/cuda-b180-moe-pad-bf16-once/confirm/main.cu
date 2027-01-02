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
template<class T>struct Buf{
    T*p{};size_t n;
    explicit Buf(size_t n):n(n){CU(cudaMalloc(&p,n*sizeof(T)));}
    ~Buf(){cudaFree(p);}
    void fill(const std::vector<T>&h){need(h.size()<=n,"overflow");CU(cudaMemcpy(p,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));}
    void paint(int c,cudaStream_t s){CU(cudaMemsetAsync(p,c,n*sizeof(T),s));}
    auto get()const{std::vector<T>r(n);CU(cudaMemcpy(r.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return r;}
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
        CU(cudaStreamEndCapture(s,&graph));size_t n=0;CU(cudaGraphGetNodes(graph,nullptr,&n));need(n==size_t(batch)*((k=='A'||k=='R'||k=='F')?2:1),"graph");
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
        std::fprintf(stderr,"%s sm%d%d sms %d L2 %d\n",p.name,p.major,p.minor,p.multiProcessorCount,p.l2CacheSize);
        if(p.major*10+p.minor!=NINFERNO_BUILD_ARCH)return 3;
        return ninferno::ops::detail::moe::probe::run(std::stoi(argv[1]),std::stoi(argv[2]));
    }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}

namespace ninferno::ops::detail::moe::probe {
void trial(int k,int rows,int pad,int off,int ns,int seed,cudaStream_t s,bool poison){
    const int live=k-pad;
    std::mt19937 rng(seed+k+rows+off);
    Buf<uint16_t> inputRow(size_t(rows)*live+off);
    std::vector<uint16_t> h(inputRow.n);
    for(size_t i=0;i<h.size();++i)h[i]=uint16_t(poison?i:rng());
    inputRow.fill(h);
    Buf<uint16_t> out(size_t(rows)*k+2*G+off);
    CU(cudaDeviceSynchronize());
    const auto* x=inputRow.p+off;
    auto* dst=out.p+G+off;
    auto go=[&](char arm){
        if(arm=='A'||arm=='R'){
            CU(cudaMemcpy2DAsync(dst,size_t(k)*2,x,size_t(live)*2,size_t(live)*2,rows,cudaMemcpyDeviceToDevice,s));
            CU(cudaMemset2DAsync(dst+live,size_t(k)*2,0,size_t(pad)*2,rows,s));
        }else launch_padded_input(x,live,k,rows,dst,s);
    };
    const std::string names=(off || (std::uint64_t(live)+k)*2*rows>device_class().l2_bytes)?"ARF":"ARQ";
    std::vector<uint16_t> ref;
    for(char arm:names){
        const unsigned marker=arm=='A'?0xa5:0x5a;
        out.paint(marker,s);go(arm);CU(cudaStreamSynchronize(s));
        auto y=out.get();guard(y,marker);
        for(int i=0;i<off;++i)need(y[G+i]==257*marker,"offset");
        if(arm=='A'){
            ref=y;
            for(int r=0;r<rows;++r){
                auto* d=y.data()+G+off+size_t(r)*k;
                need(!std::memcmp(d,h.data()+off+size_t(r)*live,2*live),"copied row");
                for(int j=live;j<k;++j)need(!d[j],"zero tail");
            }
        }else need(!std::memcmp(y.data()+G+off,ref.data()+G+off,size_t(rows)*k*2),"packed bits");
    }
    need(inputRow.get()==h,"input");
    if(poison)return;
    std::string tag=std::string(off?"offset":"pad")+std::to_string(pad)+","+std::to_string(k)+","+std::to_string(rows)+","+std::to_string(seed);
    race(names,ns,std::clamp(2000000/(k*rows),1,24),rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    trial(512,256,8,0,ns,seed,s,true);
    trial(512,513,128,4,ns,seed,s,true);
    trial(520,513,16,1,ns,seed,s,true);
    trial(64,65538,8,0,ns,seed,s,true);
    for(int t:{1,7,32,211,1024})trial(2816,t,128,1,ns,seed,s,false);
    for(auto shape:std::vector<std::pair<int,int>>{{256,64},{520,16},{1536,64},{1792,128},{2048,8},{2304,256},{2560,256},{2816,256},{3072,256},{2816,128},{3072,192},{3328,64},{4096,248},{5120,24},{6144,128}})
        for(int t:{1,2,4,8,17,32,43,64,128,135,256,512,1024,1536,2048,3072,4096})trial(shape.first,t,shape.second,0,ns,seed,s,false);
    std::fprintf(stderr,"PASS BF16 exhaustive pattern and scalar copy oracle, slop, strides, grid limits.\n");
    CU(cudaStreamDestroy(s));return 0;
}
}
