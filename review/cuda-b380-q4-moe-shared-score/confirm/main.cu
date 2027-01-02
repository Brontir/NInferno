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
        CU(cudaStreamEndCapture(s,&graph));size_t n=0;CU(cudaGraphGetNodes(graph,nullptr,&n));need(n==size_t(batch)*(1),"graph");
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
using S3=StagedSchedule<64,64,2,2,3>;
using S4=StagedSchedule<64,64,2,2,4>;
constexpr auto Store=Epilogue::Store;
template<class S>void original(GemmArgs a,cudaStream_t s) {
    staged_kernel<S,Store><<<dim3(1,(a.tokens+63)/64),S::kThreads,staged_shared_bytes<S>(),s>>>(a);
}
template<class S>void reg(GemmArgs a,cudaStream_t s) {
    rmma_kernel<Bf16Decoder,S,Store><<<dim3(1,(a.tokens+S::kTokensPerCta-1)/S::kTokensPerCta),S::kThreads,0,s>>>(a);
}
void trial(int T,int pad,bool integer,int ns,int seed,cudaStream_t s) {
    const int K=2048,ld=K+pad*8,ldo=pad?7:1;
    std::mt19937 rng(seed+T+pad*31);
    Buf<BF> in(T*ld), weight((pad+1)*K), out(ldo*T+2*G);
    auto values=[&](size_t n) {
        std::vector<BF> data(n);
        for(auto& d:data) {
            unsigned int u=rng();
            float x=integer ? (int(u%9)-4)/16.f : (int(u%16385)-8192)/16384.f;
            d=__float2bfloat16_rn(x);
        }
        return data;
    };
    auto x=values(in.n),w=values(weight.n);
    in.fill(x);weight.fill(w);
    GemmArgs a{};a.x=in.p;a.ldx=ld;a.k=K;a.tokens=T;a.rows=1;
    a.codes=reinterpret_cast<const uint8_t*>(weight.p);a.row_begin=pad;
    a.ld[0]=ldo;a.out[0]=out.p+G;a.segment_end[0]=1;
    const auto go=[&](char c){
        switch(c){
            case 'F': single_row_staged<<<(T+7)/8,32,0,s>>>(a);break;
            case 'B': single_row_staged_full<<<(T+7)/8,32,0,s>>>(a);break;
            case 'V': reg<RmmaSchedule<4,1,1,1>>(a,s);break;
            case 'W': reg<RmmaSchedule<4,1,1,2>>(a,s);break;
            case 'Z': reg<RmmaSchedule<1,1,1,1>>(a,s);break;
            default: if(T<64)original<S3>(a,s);else original<S4>(a,s);break;
        }
        CU(cudaGetLastError());
    };
    const std::string names="ARBVWFZ";
    std::vector<BF> check(out.n);
    std::memset(check.data(),0x76,out.n*sizeof(BF));
    const auto tag=std::string(pad?"strided":"packed")+",2048,"+std::to_string(T)+","+std::to_string(seed);
    for(char c:names){
        out.paint(0x76,s);go(c);CU(cudaStreamSynchronize(s));
        auto r=out.get();
        if(c=='A'){
            for(int t=0;t<T;++t){
                BF v=r[G+t*ldo];
                if(integer){
                    float sum=0;
                    for(int k=0;k<K;++k)sum+=__bfloat162float(x[t*ld+k])*__bfloat162float(w[K*pad+k]);
                    v=__float2bfloat16_rn(sum);
                }
                check[G+t*ldo]=v;
            }
        }
        if(std::memcmp(check.data(),r.data(),out.n*sizeof(BF))) {
            std::fprintf(stderr,"Mismatch %s arm %c integer=%d\n",tag.c_str(),c,int(integer));
            need(false,"all BF16 bytes, tails and guards");
        }
    }
    if(!integer)race(names,ns,8,rng,s,tag,go,[](){});
}
int run(int ns,int seed) {
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    CU(cudaFuncSetAttribute((staged_kernel<S3,Store>),cudaFuncAttributeMaxDynamicSharedMemorySize,staged_shared_bytes<S3>()));
    CU(cudaFuncSetAttribute((staged_kernel<S4,Store>),cudaFuncAttributeMaxDynamicSharedMemorySize,staged_shared_bytes<S4>()));
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(int t:{1,3,7,8,9,16,17,31,63,64,65,123,128,255,577,1025,2049,4097})trial(t,1,true,ns,seed,s);
    for(int t:{17,18,23,31,39,48,62,63,64,71,79,97,127,129,161,256,321,384,507,513,701,1023,1280,1536,2048,3072,4095,5632,8065,8192})for(int p:{0,1})trial(t,p,false,ns,seed,s);
    CU(cudaStreamDestroy(s));
    std::fprintf(stderr,"PASS independent dyadic CPU oracle and arbitrary BF16 parity with staged MMA including row offsets, strides, tails and guards.\n");
    return 0;
}
}
