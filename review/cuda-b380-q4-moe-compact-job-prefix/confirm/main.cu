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
        CU(cudaStreamEndCapture(s,&graph));size_t n=0;CU(cudaGraphGetNodes(graph,nullptr,&n));need(n==size_t(batch)*(k=='A'||k=='R'||k=='W'?1:3),"graph");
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
void trial(int E,int K,int t,int width,int shape,int ns,int seed,cudaStream_t stream){
    const int a=K*t,tickets=shape==1?513:0,N=a*5+1+tickets;
    std::mt19937 rng(seed+E+t+shape);
    std::vector<int> ids(a);
    for(int r=0;r<t;++r){
        std::vector<int> experts(E);std::iota(experts.begin(),experts.end(),0);
        const int limit=shape==0?E:shape==1?K:std::min(E,4*K);
        if(shape!=1){
            if(shape==3){
                int pick=0;
                for(int e=0;e<K;++e){
                    int q=-1;
                    do{q=(int(rng()%32)) + (e%2?0:(rng()%8)*32);}while(std::find(experts.begin(),experts.begin()+pick,q)!=experts.begin()+pick);
                    experts[pick++]=q;
                }
            }else if(shape==4)std::fill(experts.begin(),experts.end(),E-1);
            else std::shuffle(experts.begin(),experts.begin()+limit,rng);
        }
        for(int j=0;j<K;++j)ids[r*K+j]=experts[j];
    }
    Buf<int> inputs(a),state(N+2*G);inputs.fill(ids);
    auto* first=state.p+G;
    PlanArgs plan{};
    plan.ids=inputs.p;plan.assignments=a;plan.top_k=K;plan.experts=E;plan.job_columns=width;
    plan.packed_token=first;plan.slot_of=first+a;plan.job_expert=first+2*a;
    plan.job_begin=first+3*a;plan.job_count=first+4*a;plan.job_total=first+5*a;
    plan.zero_tickets=first+5*a+1;plan.zero_count=tickets;
    auto go=[&](char c){
        if(c=='B')launch_compact_tiles(plan,stream);
        else launch_windows<32>(plan,stream);
    };
    const std::string tag=std::string("E")+std::to_string(E)+"_w"+std::to_string(width)+"_d"+std::to_string(shape)+","+std::to_string(K)+","+std::to_string(t)+","+std::to_string(seed);
    const std::string names="ARB";
    std::vector<int> target(N,0x5a5a5a5a);
    int slot=0,jobs=0;
    std::vector<std::vector<int>> bins(E);
    for(int j=0;j<a;++j)bins[ids[j]].push_back(j);
    for(int e=0;e<E;++e){
        int first=slot;
        for(int j:bins[e]){target[slot]=j/K;target[a+j]=slot++;}
        for(int b=first;b<slot;b+=width){
            target[2*a+jobs]=e;target[3*a+jobs]=b;target[4*a+jobs]=std::min(width,slot-b);jobs++;
        }
    }
    target[5*a]=jobs;
    for(int i=0;i<tickets;++i)target[5*a+1+i]=0;
    for(char c:names){
        state.paint(0x5a,stream);go(c);
        auto v=state.get();guard(v,0x5a);
        if(std::memcmp(v.data()+G,target.data(),N*4))throw std::runtime_error("oracle "+tag+" "+c);
    }
    need(inputs.get()==ids,"ids"); if(ns) race(names,ns,4,rng,stream,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(int E:{8,33,127,255,256})
        for(int t:{4097,8191,8193,16383})trial(E,8,t,8,4,0,seed,s);
    for(int shape:{0,1,2,3})for(int width:{8,16,32,64})
        for(int t:{4097,4359,5888,7235,8191,8192,8193,9111,11676,13824,16000,16383})trial(256,8,t,width,shape,ns,seed,s);
    CU(cudaStreamDestroy(s));std::fprintf(stderr,"PASS complete independent CPU plan, job list, unused jobs, ticket clearing and guards.\n");return 0;
}
}
