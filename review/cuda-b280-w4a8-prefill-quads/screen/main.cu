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
void trial(int k,int rows,int pad,int group,int ns,int seed,cudaStream_t s,bool poison){
    const int ldx=k+pad;
    const int ld=group==1?((k+127)/128)*128:k;
    const int blocks=ld/32;
    const int N=ld*rows,M=blocks*rows;
    std::mt19937 rng(seed+k+rows+group);
    auto h=input(rows*ldx,ldx,rng,poison);
    Buf<BF> x(h.size());x.fill(h);
    Buf<int8_t> codes(N+2*G);Buf<float> scales(M+2*G),sums(M+2*G);
    auto go=[&](char c){
        if(c=='A'||c=='R')w4a8_quantize_kernel<<<(M+255)/256,256,0,s>>>(x.p,ldx,k,ld,rows,group,codes.p+G,scales.p+G,sums.p+G);
        else if(c=='C') stream_w4<0><<<(M+255)/256,256,0,s>>>(x.p,ldx,k,ld,rows,group,codes.p+G,scales.p+G,sums.p+G);
        else if(c=='D') stream_w4<1><<<(M+255)/256,256,0,s>>>(x.p,ldx,k,ld,rows,group,codes.p+G,scales.p+G,sums.p+G);
        else if(c=='F') stream_w4<2><<<(M+255)/256,256,0,s>>>(x.p,ldx,k,ld,rows,group,codes.p+G,scales.p+G,sums.p+G);
        else w4a8_quads<1><<<(M+63)/64,256,0,s>>>(x.p,ldx,k,ld,rows,group,codes.p+G,scales.p+G,sums.p+G);
        CU(cudaGetLastError());
    };
    const auto tag=std::string("w4g")+std::to_string(group)+(pad?"Pitch":"")+(ld!=k?"Pad":"")+","+std::to_string(k)+","+std::to_string(rows)+","+std::to_string(seed);
    const std::string names="ARBCDF";
    std::vector<int8_t> y;std::vector<float> z,w;
    for(char c:names){
        const unsigned mark=c=='A'?0xa5:0x5a;
        codes.paint(mark,s);scales.paint(mark,s);sums.paint(mark,s);go(c);
        auto b=codes.get();auto f=scales.get();auto u=sums.get(); guard(b,mark);guard(f,mark);guard(u,mark);
        if(c=='A'){y=b;z=f;w=u;}
        else {
            if(std::memcmp(y.data()+G,b.data()+G,N)||std::memcmp(z.data()+G,f.data()+G,M*4)||std::memcmp(w.data()+G,u.data()+G,M*4)) throw std::runtime_error("device mismatch "+tag+" "+c);
        }
    }
    if(!poison) for(int r=0;r<rows;++r){
        if(r>=8&&r<rows-1&&r%113)continue;
        for(int p=0;p<blocks;++p){
            int src=p/(blocks/group)+p%(blocks/group)*group;
            auto at=[&](int i){return src*32>=k?0.f:__bfloat162float(h[r*ldx+src*32+i]);};
            int si=G+r*blocks+p;
            float m=0.f;for(int j=0;j<32;++j)m=std::max(m,std::abs(at(j)));
            float sc=m/127.f,inv=sc==0.f?0.f:127.f/m;
            need(sc==z[si],"oracle scale");
            int sum=0;
            for(int j=0;j<32;++j){
                const int value=std::clamp(int(std::nearbyint(at(j)*inv)),-127,127);
                sum+=value;
                if(y[G+r*ld+p*32+j]!=value)throw std::runtime_error("oracle code "+tag);
            }
            need(sum*sc==w[si],"oracle sum");
        }
    }
    if(ns) race(names,ns,std::clamp(33554432/N,2,64),rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(int group:{1,2,4}){
        for(int pad:{0,8})for(int k:{128,1408,6528,17408})
            for(bool p:{false,true})trial(k,37,pad,group,0,seed,s,p);
        for(int k:{2048,3584,4096,5120,6144,8192,12288,16384})
            for(int r:{1,8,17,65,256,1024})
                if(group==1||r<65)trial(k,r,0,group,ns,seed,s,false);
        for(int k:{1536,3456,5120,11008}) for(int r:{5,32})trial(k,r,8,group,ns,seed,s,false);
        if(group==1)for(int k:{2016,3648,4000,10016})for(int r:{17,256,2048})trial(k,r,0,group,ns,seed,s,false);
    }
    CU(cudaStreamDestroy(s));
    std::fprintf(stderr,"PASS stock byte checks, padded rows, poison, guards, CPU sampled tokens.\n");return 0;
}
}
