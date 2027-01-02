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
        CU(cudaStreamEndCapture(s,&graph));size_t n=0;CU(cudaGraphGetNodes(graph,nullptr,&n));need(n==size_t(batch)*(k=='A'||k=='R'?2:1),"graph");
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
void trial(int T,int mode,int ns,int seed,cudaStream_t s){
    int A=T*8,N=(T+7)/8,J=max_route_jobs(A),W=129+2*J+2+3*A;
    std::mt19937 rng(seed+T+mode);
    std::vector<int> experts(128),ids(A),rank(A),counts(N*128),target(W,0x53535353),order(64);
    std::vector<std::vector<std::vector<int>>> groups(128,std::vector<std::vector<int>>(N));
    std::iota(experts.begin(),experts.end(),0);
    for(int t=0;t<T;t++){
        int lim=mode==0?128:mode==1?8:mode==2?32:8+(rng()%120);
        std::shuffle(experts.begin(),experts.begin()+lim,rng);
        for(int j=0;j<8;j++)ids[t*8+j]=experts[j];
    }
    for(int t=0;t<N;t++){
        order.resize(std::min(64,A-t*64));std::iota(order.begin(),order.end(),t*64);std::shuffle(order.begin(),order.end(),rng);
        for(int i:order){int e=ids[i];rank[i]=counts[t*128+e]++;groups[e][t].push_back(i);}
    }
    int touched=0,jobs=0,used=0;
    for(int e=0;e<128;e++){
        target[e]=used;
        for(auto&tile:groups[e])for(int i:tile){
            target[129+2*J+2+i]=used;target[129+2*J+2+A+used]=i/8;target[129+2*J+2+2*A+used]=e;used++;
        }
        touched+=used>target[e];
        for(int j=0;j<used-target[e];j+=64){target[129+jobs]=e;target[129+J+jobs]=j;jobs++;}
    }
    need(used==A&&jobs<=J,"size");
    target[128]=A;target[129+2*J]=jobs;target[129+2*J+1]=touched;
    Buf<int> state(W+2*G),h(counts.size()),b(counts.size()+2*G),r(A),q(A);h.fill(counts);q.fill(ids);r.fill(rank);
    int* x=state.p+G,* y=x+129,* z=y+J,* j=z+J,* i=j+2,* t=i+A,* e=t+A;
    auto go=[&](char c){
        if(c=='B')tile_prefix<8,512><<<(N+7)/8,512,0,s>>>(h.p,N,x,y,z,j,q.p,r.p,A,i,t,e);
        else if(c=='D')tile_prefix<16,1024><<<(N+15)/16,1024,0,s>>>(h.p,N,x,y,z,j,q.p,r.p,A,i,t,e);
        else if(c=='V')tile_prefix<16,512><<<(N+15)/16,512,0,s>>>(h.p,N,x,y,z,j,q.p,r.p,A,i,t,e);
        else{
            if(N>=128)scan_kernel<8><<<1,1024,0,s>>>(h.p,N,b.p+G,x,y,z,j);
            else scan_kernel<1><<<1,128,0,s>>>(h.p,N,b.p+G,x,y,z,j);
            index_kernel<<<(A+255)/256,256,0,s>>>(q.p,r.p,b.p+G,A,i,t,e);
        }
        CU(cudaGetLastError());
    };
    const std::string names="ARBDV",tag="slice"+std::to_string(mode)+",128,"+std::to_string(T)+","+std::to_string(seed);
    for(char c:names){
        state.paint(0x53,s);b.paint(0x27,s);go(c);
        auto v=state.get();guard(v,0x53);guard(b.get(),0x27);
        if(std::memcmp(v.data()+G,target.data(),W*4))throw std::runtime_error("oracle "+tag+" "+c);
    }
    if(ns) race(names,ns,12,rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(int t:{257,263,288,319,320,321,384,420,511,512,513,640,768,896,1008,1016,1017,1024,1025,1280,1536,1792,2048,2049,2304,2560,3072,3584,3840,4095,4096})for(int d:{0,1,2,3})trial(t,d,ns,seed,s);
    CU(cudaStreamDestroy(s));std::fprintf(stderr,"PASS independent grouped order, offsets, jobs, slot permutation and guards.\n");
    return 0;
}
}
