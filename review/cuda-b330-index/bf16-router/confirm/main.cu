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
void trial(int E,int K,int T,int shape,bool oracle,int ns,int seed,cudaStream_t s){
    int L=K+(shape?8:0),sms=device_class().sms;
    int x=(E+63)/64,tiles=x*((T+7)/8),nt=tiles<=sms?1:2;
    if((nt==2&&x*((T+15)/16)>2*sms)||size_t(8*nt)*(K+16)*2>kMaxSharedBytesPerBlock)return;
    std::mt19937 rng(seed+T+K+shape);
    std::vector<BF> h=input(L*T,K,rng,false);
    std::vector<BF> w=input(K*E,K,rng,false),b=input(E,E,rng,false);
    if(oracle)for(auto* arr:{&h,&w})for(auto& u:*arr)u=__float2bfloat16_rn(float(int(rng()%9)-4)/16.f);
    std::vector<float> bf(E);for(int i=0;i<E;i++)bf[i]=__bfloat162float(b[i]);
    Buf<BF> xx(h.size()),ww(w.size()),bb(E);Buf<float> fb(E),out(T*E+2*G);
    xx.fill(h);ww.fill(w);bb.fill(b);fb.fill(bf);
    GemmArgs a{};a.pdl=shape!=0&&device_class().features.pdl;a.x=xx.p;a.w.codes=reinterpret_cast<const uint8_t*>(ww.p);a.w.k=K;
    a.ldx=L;a.rows=E;a.tokens=T;a.out_f32=out.p+G;
    if(shape==2)a.bias=fb.p;
    if(shape==1){a.bias=bb.p;a.bias_bf16=true;}
    auto go=[&](char c){
        if(c=='D')need(launch_router_staged(a,sms,s),"trial");
        else if(c=='W'){
            const auto tile=[&]<int Nt>(){
                launch_moe_schedule<generic::Bf16Decoder,generic::RmmaSchedule<4,1,1,Nt>,Stage::Router>(a,dim3(x,(T+8*Nt-1)/(8*Nt)),s);
            };
            if(2*x*((T+7)/8)<=sms)tile.template operator()<1>();
            else if(2*x*((T+31)/32)<=sms)tile.template operator()<4>();
            else tile.template operator()<8>();
        }else need(launch_stock(a,sms,s),"stock");
        CU(cudaGetLastError());
    };
    const bool active=2*tiles<=sms&&K%512==0&&E%16==0;
    const std::string names="ARWD",tag=std::string(active?"active":"control")+"n"+std::to_string(nt)+"e"+std::to_string(E)+"p"+std::to_string(shape)+","+std::to_string(K)+","+std::to_string(T)+","+std::to_string(seed);
    std::vector<float> stock;
    for(char c:names){
        const unsigned mark=c=='A'?0xa5:0x5a;
        out.paint(mark,s);go(c);
        auto v=out.get();guard(v,mark);
        if(c=='A'){stock=v;continue;}
        if(std::memcmp(v.data()+G,stock.data()+G,T*E*4))throw std::runtime_error("bytes "+tag+" arm "+c);
    }
    if(oracle)for(int e=0;e<E;e++)for(int t=0;t<T;t++){
        float y=0;
        for(int p=0;p<K;p++)y+=__bfloat162float(h[t*L+p])*__bfloat162float(w[e*K+p]);
        if(shape)y+=bf[e];
        need(y==stock[G+t*E+e],"reference");
    }
    if(ns) race(names,ns,12,rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(int h:{0,1,2})for(int t:{1,8,13,16,19,32,41})trial(80,2048,t,h,true,0,seed,s);
    for(int e:{48,96,128,192,256,384,512}){
        int cap=8*(device_class().sms/(2*((e+63)/64)));
        for(int k:{512,1024,1536,2048,2560,3072,4096,5120,6144}){
            std::vector<int> tests{1,8,9,13,16,19,24,31,32,49,64,cap-1,cap,cap+1,cap+8};
            std::sort(tests.begin(),tests.end());tests.erase(std::unique(tests.begin(),tests.end()),tests.end());
            for(int t:tests)if(t>0&&t<=cap+8)trial(e,k,t,(t+k/512)%3,false,ns,seed,s);
        }
        for(int k:{768,1536,2048,2304})for(int h:{0,1,2})trial(e-1,k,9,h,true,0,seed,s);
    }
    CU(cudaStreamDestroy(s));std::fprintf(stderr,"PASS stock FP32 logits, dyadic CPU reference, guards.\n");
    return 0;
}
}
