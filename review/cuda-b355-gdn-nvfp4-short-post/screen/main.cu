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
namespace ninferno::ops::detail::probe {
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
        return ninferno::ops::detail::probe::run(std::stoi(argv[1]),std::stoi(argv[2]));
    }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}

namespace ninferno::ops::detail::probe {

Tensor tensor(void*p,int w,int h=1){
    Tensor t;t.data=p;t.ne[0]=w;t.ne[1]=h;return t;
}
void trial(int tokens,int mode,int ns,int seed,cudaStream_t stream){
    constexpr int C=kGdnChannels,Q=kGdnQueryRows,V=kGdnValueRows;
    std::mt19937 rnd(seed+tokens*263+mode*977);
    const int base=1,init=mode==3?base+tokens/2:0;
    int mask=mode==1?tokens*3/4:mode==2?-1:tokens+3;
    int valid=mode?std::clamp(mask,0,tokens):tokens;
    int slots=tokens+2;
    auto h=input(C*tokens,C,rnd,false),w=input(C*4,C,rnd,false),state=input(slots*3*C,C,rnd,false);
    Buf<BF> x(h.size()),wt(w.size()),mem(state.size()),out(C*tokens+2*G);
    x.fill(h);wt.fill(w);
    Buf<int> ptr(3);
    ptr.fill({base,init,mask});
    auto a=tensor(x.p,C,tokens),weight=tensor(wt.p,C,4),states=tensor(mem.p,C*3,slots);
    auto bp=tensor(ptr.p,1),ip=tensor(ptr.p+1,1),vp=tensor(mode?ptr.p+2:nullptr,1);
    auto q=tensor(out.p+G,Q,tokens),k=tensor(out.p+G+Q*tokens,Q,tokens),v=tensor(out.p+G+2*Q*tokens,V,tokens);
    auto go=[&](char key){
        if(key=='B')gdn_projected_conv_snapshot_launch(a,weight,states,vp,ip,bp,q,k,v,stream);
        else if(key=='C'||key=='D'){
            auto y=SnapshotHistoryPublish{mem.p,ptr.p,C};
            auto fun=key=='C'?nvfp4_gdn_conv_post_kernel<1,8,SnapshotHistoryPublish>:nvfp4_gdn_conv_post_kernel<2,8,SnapshotHistoryPublish>;
            fun<<<C/32,key=='C'?32:64,0,stream>>>(x.p,wt.p,mem.p,ptr.p+1,mode?ptr.p+2:nullptr,
                out.p+G,out.p+G+Q*tokens,out.p+G+2*Q*tokens,tokens,y);
        }else nvfp4_gdn_snapshot_post_launch(a,weight,states,vp,ip,bp,q,k,v,stream);
        CU(cudaGetLastError());
    };
    auto reset=[&](){mem.fill(state);out.paint(0x55,stream);};
    std::vector<BF> ref,state_ref;
    const std::string names="ARBCD";
    for(char key:names){
        reset();go(key);
        auto dst=out.get(),saved=mem.get();
        guard(dst,0x55);
        if(key=='A'){ref=dst;state_ref=saved;}
        need(!std::memcmp(dst.data(),ref.data(),2*dst.size()),"post mismatch");
        need(!std::memcmp(saved.data(),state_ref.data(),2*saved.size()),"state mismatch");
    }
    auto gold=state;
    for(int r=0;r<C;r++){
        BF history[4];
        for(int p=0;p<3;p++)history[p]=state[(init*3+p)*C+r];
        for(int t=0;t<tokens;t++){
            float z=0;
            if(t<valid){
                history[3]=h[t*C+r];
                for(int p=0;p<4;p++)z=std::fma(float(w[p*C+r]),float(history[p]),z);
                z=z/(1.f+std::exp(-z));
                for(int p=0;p<3;p++)gold[(3*(base+t)+p)*C+r]=history[p]=history[p+1];
            }
            int ix=r<Q?t*Q+r:r<2*Q?(tokens+t)*Q+r-Q:2*Q*tokens+t*V+r-2*Q;
            float b=float(ref[G+ix]);
            need(std::fabs(b-z)<=0.004f*std::fabs(z)+1e-8f,"CPU conv");
        }
    }
    need(!std::memcmp(gold.data(),state_ref.data(),2*gold.size()),"CPU snapshots");
    if(!ns)return;
    std::string tag="mask"+std::to_string(mode)+","+std::to_string(C)+","+std::to_string(tokens)+","+std::to_string(seed);
    race(names,ns,24,rnd,stream,tag,go,reset);
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::printf("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us\n");
    for(int t:{1,2,3,4,5,6,7,8,9,12,16,17,24,32,64,128})
        for(int m:{0,1,2,3})trial(t,m,m==3?0:ns,seed,s);
    CU(cudaStreamDestroy(s));
    std::fprintf(stderr,"PASS snapshots and QKV exact, CPU convolution within BF16 rounding, masks, slots, guards.\n");
    return 0;
}
}
