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
using Ptr=const uint8_t*;
void trial(bool back,int planes,int E,int count,int first,int sparse,int ns,int seed,cudaStream_t s,bool checkonly,bool full=false){
    std::mt19937 rng(seed+E+count*17+planes);
    constexpr int stride=256;
    Buf<uint8_t> vram(E*stride),original(E*stride);
    Buf<Ptr> table(E*planes+2*G);
    Buf<int> owner(E);
    Buf<uint8_t> plan(sizeof(StagePlan)+2*G);
    std::vector<uint8_t> bytes(original.n),expected_bytes(original.n,0xae);
    for(auto& c:bytes)c=uint8_t(rng());
    original.fill(bytes);
    std::vector<int> owners(E);
    std::iota(owners.begin(),owners.end(),0);
    std::shuffle(owners.begin(),owners.end(),rng);
    for(auto& v:owners)if(int(rng()%100)<sparse)v=-1;
    owner.fill(owners);
    std::vector<Ptr> initial(table.n,original.p+3),expected=initial;
    StageArgs a{};
    a.plan=plan.p+G;a.planes=planes;a.experts=E;a.slot_bytes=stride;
    a.cache.slots=E;a.cache.slot_base=vram.p;a.cache.expert_of=owner.p;
    for(int q=0;q<planes;q++){
        if(q%3==0)a.tables[q/3]=table.p+G+q*E;
        a.at[q]=16*q;
        a.cache.bank[q]=(!full&&q%3==1)?nullptr:original.p+16*q;
        a.cache.plane[q]=(!full&&q%3==1)?0:stride;
        a.chunks[q]=(!full&&q%3==1)?0:1;
        a.chunks_per_expert+=a.chunks[q];
    }
    StagePlan wanted;
    std::memset(&wanted,0x33,sizeof(wanted));
    if(back)wanted.count=count;
    for(int i=0;i<count;++i){
        int slot=first+i,e=owners[slot],src=std::max(e,0);
        for(int q=0;q<planes;++q){
            auto offset=q*16;
            auto p=(!full&&q%3==1)?nullptr:original.p+src*stride+offset;
            if(back){
                wanted.src[i][q]=p;wanted.dst[i]=vram.p+slot*stride;
                if(p)std::copy_n(bytes.data()+src*stride+offset,16,expected_bytes.data()+slot*stride+offset);
            }
            if(e>=0)expected[G+q*E+e]=back&&p?vram.p+slot*stride+offset:p;
        }
    }
    std::string names="ARD";
    auto go=[&](char arm){
        if(arm=='A'||arm=='R'||count<64)lend_kernel<<<1,256,0,s>>>(a,first,count,back);
        else{
            unsigned threads=arm=='B'?32:256;
            auto fn=back?lend_slots<true>:lend_slots<false>;
            fn<<<1,threads,0,s>>>(a,first,count);
        }
        CU(cudaGetLastError());
    };
    for(char arm:names){
        table.fill(initial);CU(cudaStreamSynchronize(io));
        plan.paint(0x33,s);vram.paint(0xae,s);go(arm);
        if(back)stage_copy_kernel<<<3,256,0,s>>>(a);
        CU(cudaStreamSynchronize(s));
        auto data=plan.get();guard(data,0x33);
        need(!std::memcmp(data.data()+G,&wanted,sizeof(wanted)),"plan order");
        need(table.get()==expected,"call table");
        need(vram.get()==expected_bytes,"copied payload");
        need(owner.get()==owners&&original.get()==bytes,"input");
    }
    if(checkonly)return;
    const auto tag=std::string(back?"back":"lend")+std::to_string(planes)+"e"+std::to_string(sparse)+(full?"full":"")+","+std::to_string(E)+","+std::to_string(count)+","+std::to_string(seed);
    race(names,ns,64,rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(bool back:{false,true})for(int p:{6,9}){
        for(int count:{1,7,31,32,33,57,65,136,255,256,257,511,1021})for(int empty:{33,100})
            trial(back,p,count+3,count,2,empty,ns,seed,s,true);
        for(bool full:{false,true})for(int e:{256,512})for(int empty:{0,25})for(int n:{7,33,63,64,65,88,111,135,174,207,255,256,302,443,512})
            if(n<=e)trial(back,p,e,n,0,empty,ns,seed,s,false,full);
    }
    std::fprintf(stderr,"PASS lend, restore plans, table slots, payload, guards and owners.\n");
    CU(cudaStreamDestroy(s));return 0;
}
}
