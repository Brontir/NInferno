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
        std::fprintf(stderr,"%s sm%d%d sms %d\n",p.name,p.major,p.minor,p.multiProcessorCount);
        if(p.major*10+p.minor!=NINFERNO_BUILD_ARCH)return 3;
        return ninferno::ops::detail::sparse::probe::run(std::stoi(argv[1]),std::stoi(argv[2]));
    }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}

namespace ninferno::ops::detail::sparse::probe {
__host__ __device__ unsigned noise(unsigned v){
    v ^= v>>16;
    v *= 0x7feb352du;
    v ^= v>>15;
    v *= 0x846ca68bu;
    return v ^ (v>>16);
}
__global__ void init_data(unsigned* codes,std::uint16_t* scales,std::size_t n,unsigned seed){
    const int tid=threadIdx.x+blockIdx.x*blockDim.x;
    for(int i=tid;i<n/4;i+=gridDim.x*blockDim.x)codes[i]=noise(i+seed);
    for(int i=tid;i<n/32;i+=gridDim.x*blockDim.x)scales[i]=(6+(noise(i+seed)%3))<<10;
}
void trial(int T,int shape,bool oracle,int ns,int seed,cudaStream_t s,Buf<uint8_t>& codes,Buf<uint16_t>& scales){
    int A=T;
    std::mt19937 rng(seed+T+shape);
    std::vector<int> offsets{0,T};
    std::vector<BF> h(A*kHidden,__float2bfloat16_rn(0.f));
    Buf<BF> x(h.size()),out(A*kIntermediate+2*G);
    auto at=[](int t,int p){return (t*41+241*p)%kHidden;};
    if(oracle)for(int t=0;t<A;t++)for(int p=0;p<8;p++)h[t*kHidden+at(t,p)]=__float2bfloat16_rn((p%4-2)*.5f);
    else h=input(A*kHidden,kHidden,rng,false);
    x.fill(h);
    auto go=[&](char c){
        auto launch=[&]<int W,int S>(){scale_gate<W,S><<<dim3(32/W,(T+7)/8),W*32,0,s>>>(x.p,T,codes.p,reinterpret_cast<uint8_t*>(scales.p),out.p+G);};
        if(c=='X')warp_gate<2,3><<<dim3(16,(T+7)/8),64,0,s>>>(x.p,T,codes.p,reinterpret_cast<uint8_t*>(scales.p),out.p+G);
        else if(c=='B')launch.template operator()<1,4>();
        else if(c=='D')launch.template operator()<2,4>();
        else if(c=='V')launch.template operator()<2,6>();
        else if(c=='C')launch.template operator()<4,4>();
        else sparse_moe_prefill_q8_gate_up_kernel<false><<<dim3(16,(T+63)/64),256,0,s>>>(x.p,nullptr,codes.p,reinterpret_cast<uint8_t*>(scales.p),out.p+G,T,nullptr);
        CU(cudaGetLastError());
    };
    const std::string names="ARXBDVC",tag="shared"+std::to_string(shape)+",2048,"+std::to_string(T)+","+std::to_string(seed);
    std::vector<BF> stock;
    for(char c:names){
        const unsigned mark=c=='A'?0xa5:0x5a;
        out.paint(mark,s);go(c);
        auto v=out.get();guard(v,mark);
        if(c=='A'){stock=v;continue;}
        if(std::memcmp(v.data()+G,stock.data()+G,A*kIntermediate*2))throw std::runtime_error("bytes "+tag+" arm "+c);
    }
    if(oracle)for(int e=0;e<1;e++)for(int t=offsets[e];t<offsets[e+1];t++){
        auto dot=[&](int row){
            float sum=0;
            for(int p=0;p<8;p++){
                int k=at(t,p),index=(e*1024+row)*kHidden+k;
                int q=int(static_cast<int8_t>(noise(index/4+seed)>>(8*(index%4))));
                float scale=std::ldexp(1.f,int(noise(index/32+seed)%3)-9);
                sum+=q*scale*((p%4-2)*.5f);
            }
            return sum;
        };
        for(int i=0;i<512;i++){
            const double a=dot(i),expected=(a/(1.+std::exp(-a)))*dot(512+i);
            const float y=__bfloat162float(stock[G+t*512+i]);
            need(std::abs(y-expected)<=.004*std::abs(expected)+1.e-7,"reference");
        }
    }
    if(ns) race(names,ns,12,rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    constexpr int n=1024*kHidden;
    Buf<uint8_t> codes(n);Buf<uint16_t> scales(n/32);
    init_data<<<1024,256,0,s>>>(reinterpret_cast<unsigned*>(codes.p),scales.p,n,seed);
    CU(cudaGetLastError());
    for(int h:{0}){
        trial(21,h,true,0,seed,s,codes,scales);
        for(int t:{1,3,7,8,9,13,16,17,20,23,24,25,31,32,33,38,41,46,47,49,56,63,64,65,71,79,80,88,96,112,120,127,128,129,144,160,176,191,192,224,255,256,288,320,384,448,512,768,1024})trial(t,h,false,ns,seed,s,codes,scales);
    }
    CU(cudaStreamDestroy(s));std::fprintf(stderr,"PASS stock BF16 bytes, dyadic CPU reference, guards.\n");
    return 0;
}
}
