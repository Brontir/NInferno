#include <chrono>
#include <cstdlib>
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

using namespace ninferno::models::qwen3_5;
using U=unsigned char;
using Clock=std::chrono::steady_clock;
struct Pinned {
    U* p{};bool registered;
    Pinned(size_t n,bool reg):registered(reg){
        if(reg){
            size_t bytes=(n+4095)/4096*4096;
            
#ifdef _MSC_VER
            p=(U*)_aligned_malloc(bytes,4096);
#else
            p=(U*)std::aligned_alloc(4096,bytes);
#endif
            need(p!=nullptr,"host allocation");
            CU(cudaHostRegister(p,bytes,cudaHostRegisterDefault));
        }else CU(cudaMallocHost(&p,n));
    }
    ~Pinned(){if(registered){cudaHostUnregister(p);
#ifdef _MSC_VER
            _aligned_free(p);
#else
            std::free(p);
#endif
}else cudaFreeHost(p);}
};
void workload(int H,int capacity,bool q8,bool registration,int ns,int seed){
    constexpr int L=5,D=128;
    const int lanes=2,slot=1;
    const size_t pitch=capacity*D*(q8?1:2);
    const size_t side=q8?capacity*4:0;
    const size_t bytes=(pitch+side)*H;
    const size_t host_k=256,host_v=512+L*bytes;
    size_t host_size=host_v+L*bytes+256;
    size_t dev_size=256+bytes*2*L*lanes;
    Buf<U> mem(dev_size);
    Pinned host(host_size,registration);
    std::mt19937 rnd(seed+H+capacity+int(registration));
    std::vector<U> bytes0(std::max(host_size,dev_size));
    for(size_t i=0;i<bytes0.size();++i)bytes0[i]=U((i/32)*35117+(i/65536)*31357+i*i+seed);
    CU(cudaMemcpyAsync(mem.p,bytes0.data(),dev_size,cudaMemcpyHostToDevice,io));
    CU(cudaStreamSynchronize(io));
    std::memcpy(host.p,bytes0.data(),host_size);
    const int rows[]={8,32,64,128,256,512,1024,capacity};
    for(int t:rows){
        if(t>capacity)continue;
        Shape main{0,pitch,size_t(t*D*(q8?1:2)),size_t(H)},sub{};
        if(q8)sub={pitch*H,side,size_t(t*4),size_t(H)};
        if(t==capacity)main={0,bytes,bytes,1},sub={};
        for(bool upload:{false,true}){
            auto run=[&](char key){
                Transfers pairs{};
                for(int p=0;p<2*L;p++)pairs.slots[p]=mem.p+128+(p*lanes+slot)*bytes;
                const size_t stride=2*lanes*bytes;
                bool group=key=='B';
                if(group)for(int p=0;p<2*L;p++)if(pairs.slots[p]!=pairs.slots[p&1]+(p/2)*stride)group=false;
                for(auto b:{main,sub}){
                    if(!b.width)continue;
                    if(group&&transfer_layers(pairs.slots[0],host.p+host_k,stride,bytes,b,L,upload,io)){
                        need(transfer_layers(pairs.slots[1],host.p+host_v,stride,bytes,b,L,upload,io),"V shape");continue;
                    }
                    for(int p=0;p<2*L;p++){
                        if(!b.width)continue;
                        auto* h=host.p+(p&1?host_v:host_k)+(p/2)*bytes+b.offset;
                        auto* d=pairs.slots[p]+b.offset;
                        auto kind=upload?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost;
                        if(b.height==1)CU(cudaMemcpyAsync(upload?d:h,upload?h:d,b.width,kind,io));
                        else CU(cudaMemcpy2DAsync(upload?d:h,b.pitch,upload?h:d,b.pitch,b.width,b.height,kind,io));
                    }
                }
            };
            auto paint=[&](int value){
                if(upload){
                    CU(cudaMemsetAsync(mem.p,value,dev_size,io));
                    if(value==0x47)std::memcpy(host.p,bytes0.data(),host_size);
                }else {
                    std::memset(host.p,value,host_size);
                    if(value==0x47)CU(cudaMemcpyAsync(mem.p,bytes0.data(),dev_size,cudaMemcpyHostToDevice,io));
                }
                CU(cudaStreamSynchronize(io));
            };
            auto get=[&](){return upload?mem.get():std::vector<U>(host.p,host.p+host_size);};
            paint(0x47);run('A');
            CU(cudaStreamSynchronize(io));
            auto wanted=get();
            std::vector<U> gold(wanted.size(),0x47);
            for(int p=0;p<2*L;p++)for(auto b:{main,sub})for(size_t row=0;row<b.height;row++){
                size_t h=(p&1?host_v:host_k)+(p/2)*bytes+b.offset+row*b.pitch;
                size_t d=128+(p*lanes+slot)*bytes+b.offset+row*b.pitch;
                std::memcpy(gold.data()+(upload?d:h),bytes0.data()+(upload?h:d),b.width);
            }
            need(wanted==gold,"DMA check");
            paint(0x47);run('B');
            CU(cudaStreamSynchronize(io));
            need(get()==gold,"grouped check");
            int batch=t>=128?1:3;
            auto timing=[&](char key){
                auto start=Clock::now();
                for(int i=0;i<batch;i++)run(key);
                CU(cudaStreamSynchronize(io));
                return std::chrono::duration<double,std::micro>(Clock::now()-start).count()/batch;
            };
            for(char c:std::string("ARB"))for(int i=0;i<2;++i)timing(c);
            const auto label=std::string(upload?"restore":"save")+(q8?"I":"H")+(registration?"reg":"pin");
            std::string order="RB";
            for(int j=0;j<ns;++j){
                std::shuffle(order.begin(),order.end(),rnd);
                for(char c:order){
                    double a1,a2,b1,b2;
                    if(rnd()&1){a1=timing('A');b1=timing(c);b2=timing(c);a2=timing('A');}
                    else {b1=timing(c);a1=timing('A');a2=timing('A');b2=timing(c);}
                    std::printf("%s,%d,%d,%d,%c,%d,%.8f,%.8f,%.8f,%.8f\n",label.c_str(),H,t,seed,c,j,a1,b1,b2,a2);
                }
            }
            std::fflush(stdout);
        }
    }
}
int run(int ns,int seed){
    CU(cudaStreamCreateWithFlags(&io,cudaStreamNonBlocking));
    std::printf("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us\n");
    for(bool reg:{true}){
        workload(2,2048,false,reg,ns,seed);
        workload(8,2048,false,reg,ns,seed);
        workload(8,4096,true,reg,ns,seed);
    }
    CU(cudaStreamDestroy(io));
    std::fprintf(stderr,"PASS DMA and grouped checkpoints against CPU boxes, complete destination guard, both directions, both pin methods.\n");
    return 0;
}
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
