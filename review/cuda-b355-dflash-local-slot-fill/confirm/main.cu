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


using U=unsigned char;
using Clock=std::chrono::steady_clock;

void workload(int H,int capacity,bool q8,int slots,int ns,int seed){
    constexpr int L=5;
    size_t bytes=size_t(128)*(q8?1:2)*capacity*H+(q8?H*4*capacity:0);
    size_t pitch=slots*bytes;
    size_t total=2*L*pitch+2*G;
    Buf<U> mem(total);
    std::mt19937 rnd(seed+slots*11+capacity+H+int(q8));
    int slot=(slots-1)/2;
    CacheView views;
    set_views(views,mem.p+G,L,H,capacity,q8,slots);
    CacheView gap=views;
    std::swap(gap.rows[1].k,gap.rows[1].v);
    need(!fill_local_planes(gap,slot,77,io),"gap");
    for(int value:{0,171}){
        auto run=[&](char key){
            if(key=='B'){
                need(fill_local_planes(views,slot,value,io),"fill");
                return;
            }
            for(std::uint32_t i=0;i<views.layer_count();i++){
                auto view=views.layer_view(i);
                auto k=view.k.slice(3,slot,1),v=view.v.slice(3,slot,1);
                CU(cudaMemsetAsync(k.data,value,k.bytes(),io));
                CU(cudaMemsetAsync(v.data,value,v.bytes(),io));
            }
        };
        for(char key:{'A','B'}){
            mem.paint(0xe4,io);run(key);auto data=mem.get();
            guard(data,0xe4);
            for(int p=0;p<2*L*slots;p++){
                auto* first=data.data()+G+p*bytes;
                int expected=p%slots==slot?value:0xe4;
                need(std::all_of(first,first+bytes,[=](U v){return v==expected;}),"slot");
            }
        }
        if(value)continue;
        int batch=3;
            auto timing=[&](char key){
                auto start=Clock::now();
                for(int i=0;i<batch;i++)run(key);
                CU(cudaStreamSynchronize(io));
                return std::chrono::duration<double,std::micro>(Clock::now()-start).count()/batch;
            };
            for(char c:std::string("ARB"))for(int i=0;i<2;++i)timing(c);

        const auto label=std::string(q8?"integer":"half")+std::to_string(capacity);
        int t=slots;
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
int run(int ns,int seed){
    CU(cudaStreamCreateWithFlags(&io,cudaStreamNonBlocking));
    std::printf("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us\n");
    for(int slots:{1,2,3,5,7}){
        workload(2,2048,false,slots,ns,seed);
        workload(2,4096,false,slots,ns,seed);
        workload(8,2048,false,slots,ns,seed);
        workload(8,4096,true,slots,ns,seed);
    }
    CU(cudaStreamDestroy(io));
    std::fprintf(stderr,"PASS byte and zero fills for all slots, planes and guards.\n");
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
