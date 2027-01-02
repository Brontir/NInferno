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
using Ptr=const uint8_t*;
using U64=unsigned long long;
void trial(bool use,int banks,int E,int held,int n,int slots,bool collect,bool cache,int ns,int seed,cudaStream_t s,bool checkonly){
    std::mt19937 rng(seed+E+held*17+n+banks);
    const int planes=banks*3;
    constexpr int stride=256;
    Buf<uint8_t> vram(E*stride),original(E*stride),staged(E*stride);
    Buf<Ptr> source(E*planes),out(E*planes+2*G);
    Buf<int> place(E+2*G),ids(n);
    Buf<uint8_t> plan(sizeof(StagePlan)+2*G);
    Buf<U64> stats(8);
    std::vector<int> request(n),active(E),slot(E+2*G,-77);
    std::vector<Ptr> base(E*planes),expected(E*planes+2*G,staged.p+3);
    std::vector<U64> total(8,13);
    std::vector<bool> resident(E);
    for(auto& q:request){q=rng()%E;active[q]=1;}
    StageArgs a{};
    a.plan=plan.p+G;a.ids=ids.p;a.assignments=n;a.admits=collect&&cache&&!use;
    a.planes=planes;a.experts=E;a.stats=collect?stats.p:nullptr;
    a.arena_begin=vram.p;a.arena_end=vram.p+vram.n;
    a.staging=staged.p;a.prestage=staged.p;a.slot_bytes=stride;
    a.staging_slots=use?0:slots;a.prestage_slot_of=place.p+G;
    a.cache.slots=cache?E:0;
    for(int q=0;q<planes;q++){
        if(q%3==0){a.tables[q/3]=source.p+q*E;a.out[q/3]=out.p+G+q*E;}
        a.at[q]=16*q;
        a.cache.bank[q]=q%3==1?nullptr:original.p+16*q;
        a.cache.plane[q]=q%3==1?0:stride;
    }
    StagePlan wanted;
    std::memset(&wanted,0x33,sizeof(wanted));
    int count=0,touched=0,misses=0;
    for(int e=0;e<E;++e){
        const bool hit=int(rng()%100)<held;
        resident[e]=hit;
        const int to=hit||count>=slots?-1:count++;
        slot[e+G]=to;
        if(active[e]){++touched;misses+=!hit;}
        for(int q=0;q<planes;++q){
            const auto idx=q*E+e;
            base[idx]=q%3==1?nullptr:(hit?vram.p:original.p)+e*stride+16*q;
            if(to>=0){
                wanted.src[to][q]=base[idx];
                wanted.dst[to]=staged.p+to*stride;
            }
            if(active[e])expected[G+idx]=(to>=0&&base[idx])?staged.p+stride*to+16*q:base[idx];
        }
    }
    wanted.count=count;
    if(use&&collect){++total[4];total[5]+=touched;total[6]+=misses;}
    source.fill(base);ids.fill(request);
    if(use)place.fill(slot);
    std::string names=E>256?"ARBD":"ARD";
    auto go=[&](char arm){
        if(use){
            if(E<=256&&collect)consume_direct_kernel<<<1,256,0,s>>>(a);
            else if(E<=256||arm=='A'||arm=='R')consume_prestaged_kernel<<<1,256,0,s>>>(a);
            else if(E<=512){
                if(arm=='B')publish_wide<512,false><<<1,512,0,s>>>(a);
                else publish_wide<512,true><<<1,512,0,s>>>(a);
            }else{
                if(arm=='B')publish_wide<1024,false><<<1,1024,0,s>>>(a);
                else publish_wide<1024,true><<<1,1024,0,s>>>(a);
            }
        }else{
            if(E<=256)ballot_prestage_kernel<<<1,256,0,s>>>(a,place.p+G);
            else if(arm=='A'||arm=='R')prestage_plan_kernel<<<1,256,0,s>>>(a,place.p+G);
            else if(E<=512){
                if(arm=='B')page_prestage<512,false><<<1,512,0,s>>>(a,place.p+G);
                else page_prestage<512,true><<<1,512,0,s>>>(a,place.p+G);
            }else{
                if(arm=='B')page_prestage<1024,false><<<1,1024,0,s>>>(a,place.p+G);
                else page_prestage<1024,true><<<1,1024,0,s>>>(a,place.p+G);
            }
        }
        CU(cudaGetLastError());
    };
    for(char arm:names){
        plan.paint(0x33,s);CU(cudaStreamSynchronize(s));
        out.fill(std::vector<Ptr>(out.n,staged.p+3));stats.fill(std::vector<U64>(8,13));
        if(!use)place.fill(std::vector<int>(place.n,-77));
        go(arm);CU(cudaStreamSynchronize(s));
        auto bytes=plan.get();
        guard(bytes,0x33);
        if(!use)need(!std::memcmp(bytes.data()+G,&wanted,sizeof(wanted)),"plan order");
        else{
            int empty=0;
            need(!std::memcmp(bytes.data()+G,&empty,sizeof(empty)),"empty plan");
            for(size_t j=G+4;j<bytes.size()-G;++j)need(bytes[j]==0x33,"plan untouched");
            need(out.get()==expected,"call table");
        }
        need(place.get()==slot,"slots");
        need(stats.get()==total,"counters");
        need(source.get()==base&&ids.get()==request,"input");
    }
    if(checkonly)return;
    std::string label=std::string(use?"use":"plan")+std::to_string(planes)+"h"+std::to_string(held);
    const std::string tag=label+","+std::to_string(E)+","+std::to_string(use?n:slots)+","+std::to_string(seed);
    race(names,ns,64,rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(bool use:{false,true})for(int b:{2,3}){
        for(int e:{1,7,31,32,33,65,136,255,256,257,511,1024})for(bool cache:{false,true})for(bool collect:{false,true})
            trial(use,b,e,42,e*3+1,e/2,collect,cache,ns,seed,s,true);
        for(int e:{256,257,320,384,512,768,1024})for(int held:{0,25,75,100}){
            if(use)for(int scale:{1,8,64})trial(use,b,e,held,e*scale,e/2,true,true,ns,seed,s,false);
            else for(int slots:{e/3,e})trial(use,b,e,held,e*2,slots,true,true,ns,seed,s,false);
        }
    }
    std::fprintf(stderr,"PASS scalar prestage plan, slot order, call tables, counters, guards, held and missed.\n");
    CU(cudaStreamDestroy(s));return 0;
}
}
