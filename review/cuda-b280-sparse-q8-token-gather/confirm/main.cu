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
std::size_t class_l2_bytes(const DeviceClass& d) noexcept{return d.l2_bytes;}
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
        std::fprintf(stderr,"%s sm%d%d sms %d\n",p.name,p.major,p.minor,p.multiProcessorCount);std::fprintf(stderr,"L2 %d\n",p.l2CacheSize);
        if(p.major*10+p.minor!=NINFERNO_BUILD_ARCH)return 3;
        return ninferno::ops::detail::sparse::probe::run(std::stoi(argv[1]),std::stoi(argv[2]));
    }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}

namespace ninferno::ops::detail::sparse::probe {
void trial(int t,int shape,int ns,int seed,cudaStream_t s,bool poison,int rotate=0){
    std::mt19937 rng(seed+t+shape);
    int M=t*kTopK,N=t*kHidden,tiles=(t+7)/8;
    auto h=input(N,kHidden,rng,poison);
    const int bytes=rotate==1?2*N:2*N*kTopK;
    const int copies=rotate?int((128LL*1024*1024-1)/bytes+1):1;
    const int sx=rotate==1||rotate==3?copies:1, sy=rotate==2||rotate==3?copies:1;
    Buf<BF> x(h.size()*sx);x.fill(h);
    for(int i=1;i<sx;++i)CU(cudaMemcpyAsync(x.p+i*h.size(),x.p,h.size()*2,cudaMemcpyDeviceToDevice,s));
    std::vector<int> idx(M),local(M),eid(M),bases(tiles*kExperts);
    std::vector<std::pair<int,int>> experts;
    for(int r=0;r<t;++r){
        int offset=shape==1?0:shape==2?int(rng()%12):int(rng()%kExperts);
        for(int i=0;i<8;i++){
            int q=8*r+i,e=(offset+3*i)%kExperts;
            if(shape==0)e=(q*37)%kExperts;
            eid[q]=e;
            local[q]=bases[r/8*kExperts+e]++;
            experts.emplace_back(e,q);
        }
    }
    std::sort(experts.begin(),experts.end());
    for(int i=0;i<M;i++)idx[experts[i].second]=i;
    int start=0;
    for(int e=0;e<kExperts;++e)for(int j=0;j<tiles;++j){
        int& offset=bases[j*kExperts+e];int count=offset;
        offset=start;start+=count;
    }
    Buf<int> ids(M),ranks(M),base(bases.size()),inverse(M+2*G);
    ids.fill(eid);ranks.fill(local);base.fill(bases);
    Buf<BF> y(kTopK*N*sy+2*G); int turn=0;
    const bool active=gather_by_token(t,device_class());
    auto go=[&](char c){
        const BF* source=x.p+(turn%sx)*h.size();
        BF* target=y.p+G+(turn%sy)*N*kTopK;
        ++turn;
        if(c=='D' && active)gather_token_kernel<<<dim3(t,kHidden/(8*kGatherThreads)),kGatherThreads,0,s>>>(source,ids.p,ranks.p,inverse.p+G,base.p,target);
        else sparse_moe_prefill_gather_kernel<false><<<M,256,0,s>>>(source,ids.p,ranks.p,inverse.p+G,base.p,target,nullptr);
        CU(cudaGetLastError());
    };
    std::string tag=std::string(active?"active":"control")+"r"+std::to_string(rotate)+std::string(shape==0?"ordered":shape==1?"equal":shape==2?"skew":"spread")+","+std::to_string(kHidden)+","+std::to_string(t)+","+std::to_string(seed);
    const std::string names="ARD";
    for(char c:names){
        const unsigned mark=c=='A'?0xa5:0x5a;
        y.paint(mark,s);inverse.paint(mark,s);turn=0;go(c);
        auto v=y.get();auto z=inverse.get();guard(v,mark);guard(z,mark);
        for(int i=0;i<M;++i){
            need(z[G+i]==idx[i],"inverse");
            if(std::memcmp(v.data()+G+idx[i]*kHidden,h.data()+(i/8)*kHidden,kHidden*2))throw std::runtime_error("row mismatch "+tag+" "+c);
        }
    }
    if(ns) race(names,ns,rotate?copies:std::clamp(4194304/N,2,64),rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(int shape=0;shape<4;++shape){
        for(int t:{1,3,33,65,191})trial(t,shape,0,seed,s,true);
        const auto& d=device_class();
        const int lo=2*d.sms,hi=static_cast<int>(class_l2_bytes(d)/4/((kTopK+1)*kHidden*2));
        if(shape==0||shape==3)for(int r:{1,2,3}){
            std::vector<int> sizes{lo,lo+(hi-lo)/4,(lo+hi)/2,hi-(hi-lo)/4,hi-1,hi,2*hi};
            if(lo>hi)sizes={lo,hi};
            for(int t:sizes)if(t>0&&t<=4096)trial(t,shape,ns,seed,s,false,r);
        }
        std::vector<int> sizes{9,27,51,63,64,69,75,80,89,96,109,128,160,192,224,255,288,320,344,384,420,479,512,576,640,701,803,896,960,1024,1111,1280,1536,2048,4096,lo-1,lo,lo+1,hi-1,hi,hi+1};
        std::sort(sizes.begin(),sizes.end());sizes.erase(std::unique(sizes.begin(),sizes.end()),sizes.end());
        for(int t:sizes)if(t>0&&t<=4096)trial(t,shape,ns,seed,s,false);
    }
    CU(cudaStreamDestroy(s));std::fprintf(stderr,"PASS independent stable sort, every packed BF16 byte, inverse, guards and poison.\n");return 0;
}
}
