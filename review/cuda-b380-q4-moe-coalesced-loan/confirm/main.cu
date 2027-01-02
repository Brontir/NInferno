#include <chrono>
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
using Ptr=const uint8_t*;
void trial(int layers,int slots,int planes,int mode,int ns,int seed,cudaStream_t s,bool checkonly) {
    constexpr int E=256, maxq=9;
    std::mt19937 rng(seed+layers+slots*17+planes);
    const int words=E*maxq*layers;
    Buf<Ptr> output(words+2*G);
    Buf<int> book(layers*E);
    Buf<uint8_t> bank(size_t(E)*2048*512*3+4096);
    Buf<uint8_t> held(4096);
    std::vector<int> owners(layers*E),counts(layers,slots);
    std::vector<Ptr> before(output.n,held.p),target;
    std::vector<StageArgs> rows(layers);
    for(int j=0;j<layers;++j) {
        auto& a=rows[j];
        a.experts=E;
        a.cache.slots=slots;
        a.cache.slot_base=held.p;
        a.cache.expert_of=book.p+j*E;
        a.planes=planes;
        for(int q=0;q<planes;q++) {
            a.tables[q/3]=output.p+G+E*(maxq*j+3*(q/3));
            const int stride=q%3==0 ? (q==0&&planes==6 ? 2048*512*2 : 2048*512) : q%3==2 ? 2048*512/128/128*4 : 0;
            a.chunks[q]=stride/16;
            a.cache.bank[q]=stride ? bank.p+(q*64+j)*16 : nullptr;
            a.cache.plane[q]=stride;
        }
        if(j==layers-1&&mode)counts[j]=std::max(1,slots/3-1);
        for(int i=0;i<maxq*E;++i)before[G+maxq*j*E+i]=held.p+17+(i%251);
    }
    auto initialize=[&](bool reverse){
        target=before;
        for(int j=0;j<layers;++j){
            auto begin=owners.begin()+j*E;
            std::iota(begin,begin+E,0);
            std::shuffle(begin,begin+E,rng);
            if(reverse)std::reverse(begin,begin+E);
            const auto& a=rows[j];
            for(int i=0;i<counts[j];++i) {
                if(mode==2&&i%3==0)begin[i]=-1;
                const int expert=begin[i];
                if(expert<0)continue;
                for(int q=0;q<planes;++q){
                    const auto* ptr=a.cache.bank[q];
                    if(ptr)ptr+=size_t(expert)*a.cache.plane[q];
                    target[G+(j*maxq+q)*E+expert]=ptr;
                }
            }
        }
        book.fill(owners);
    };
    initialize(false);
    auto go=[&](char c) {
        for(int j=0;j<layers;j+=kMoeLoanLayers) {
            const int n=std::min(layers-j,kMoeLoanLayers);
            if(c!='B'||n<4) {
                for(int i=0;i<n;++i) launch_lend(rows[j+i],0,counts[j+i],s);
            }else{
                LoanBatch b{};
                for(int i=0;i<n;++i)b.layers[i]=loan_entry(rows[j+i],counts[j+i]);
                launch_loan_batch(b,n,s);
            }
        }
    };
    const std::string tag="p"+std::to_string(planes)+"m"+std::to_string(mode)+","+std::to_string(layers)+","+std::to_string(slots)+","+std::to_string(seed);
    const std::string names="ARB";
    std::vector<Arm> arms;
    for(char c:names) {
        output.fill(before);
        go(c);CU(cudaStreamSynchronize(s));need(output.get()==target,"eager oracle");
        arms.push_back({c});
        cudaGraph_t graph{};CU(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));go(c);CU(cudaStreamEndCapture(s,&graph));
        CU(cudaGraphInstantiate(&arms.back().exec,graph,0));CU(cudaGraphDestroy(graph));
    }
    initialize(true);
    for(const auto& arm:arms){
        output.fill(before);
        CU(cudaGraphLaunch(arm.exec,s));CU(cudaStreamSynchronize(s));
        need(output.get()==target&&book.get()==owners,"graph oracle");
    }
    if(!checkonly){
        for(int mode=0;mode<2;++mode){
            auto once=[&](const Arm& arm){
                auto start=std::chrono::steady_clock::now();
                constexpr int reps=12;
                for(int r=0;r<reps;++r) {
                    if(mode==0)go(arm.name);
                    else CU(cudaGraphLaunch(arm.exec,s));
                }
                CU(cudaStreamSynchronize(s));
                return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/reps;
            };
            for(auto&arm:arms)once(arm);
            std::string label=(mode==0?"e_":"g_")+tag;
            for(int pair=0;pair<ns;++pair){
                int first=(rng()%2)+1;
                for(int i:{first,3-first}){
                    double a1,a2,b1,b2;
                    if(pair&1){b1=once(arms[i]);a1=once(arms[0]);a2=once(arms[0]);b2=once(arms[i]);}
                    else{a1=once(arms[0]);b1=once(arms[i]);b2=once(arms[i]);a2=once(arms[0]);}
                    std::printf("%s,%c,%d,%.8f,%.8f,%.8f,%.8f\n",label.c_str(),arms[i].name,pair,a1,b1,b2,a2);
                }
            }
            std::fflush(stdout);
        }
    }
    for(auto&arm:arms)CU(cudaGraphExecDestroy(arm.exec));
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(int count:{1,2,3,7,17,18,19,21,31,40}) trial(count,65,9,2,ns,seed,s,true);
    for(int layers:{4,5,8,11,15,16,17,18,19,20,26,32})for(int slots:{24,63,64,88,117})for(int planes:{6,9})for(int mode:{0,1})
        trial(layers,slots,planes,mode,ns,seed,s,false);
    CU(cudaStreamDestroy(s));
    std::fprintf(stderr,"PASS independent pointer oracle, relabeled slots after capture, holes, guard words and untouched entries.\n");
    return 0;
}
}
