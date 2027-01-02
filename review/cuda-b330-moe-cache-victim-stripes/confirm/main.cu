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
struct Cache {
    Ptr table[9*1024];
    int owners[1024], slots[1024], count;
    float heat[1024];
};
constexpr int batch=8;
void trial(int E,int slots,int planes,int misses,int shape,bool pre,int ns,int seed,cudaStream_t s){
    std::mt19937 rng(seed+E+slots+misses*17+shape*31+int(pre));
    constexpr int stride=256;
    int spare=shape==1?slots/8:0,held=slots-spare;
    if(E-held<misses)return;
    const int protected_n=std::min(held,misses>=32?4:8);
    const int touched=protected_n+misses;
    const int n=touched+(shape==2?touched/2:0);
    Buf<uint8_t> vram(E*stride),original(E*stride),staged(E*stride);
    Buf<Ptr> out(E*planes+2*G);
    Buf<int> ids(n);
    Buf<uint8_t> plan(sizeof(StagePlan)+2*G);
    Buf<U64> stats(8);
    Buf<Cache> cache(batch),old(batch);
    std::vector<Cache> before(batch);
    std::vector<int> request(n),active(E),miss,idx(E),cold;
    std::vector<Ptr> expected(E*planes+2*G,staged.p+3);
    std::vector<U64> total(8,13);
    auto& h=before[0];
    h.count=0;
    std::iota(idx.begin(),idx.end(),0);
    std::shuffle(idx.begin(),idx.end(),rng);
    for(int i=0;i<n;++i){
        request[i]=idx[i%touched<protected_n?i%touched:held+(i%touched-protected_n)];
        ++active[request[i]];
    }
    for(int e=0;e<E;++e){
        h.heat[e]=shape==0?float(rng()%2048)/2048.f:shape==1?0.f:shape==2?float(rng()%7):float(E-e);
        h.slots[e]=-1;
    }
    for(int i=0;i<slots;++i){
        h.owners[i]=i<held?idx[i]:-1;
        if(i<held)h.slots[idx[i]]=i;
        if(i>=protected_n)cold.push_back(i);
    }
    std::shuffle(h.owners,h.owners+slots,rng);
    cold.clear();
    for(int i=0;i<slots;i++){
        const int e=h.owners[i];
        if(e>=0)h.slots[e]=i;
        if(e<0||!active[e])cold.push_back(i);
    }
    for(int e=0;e<E;++e){
        if(active[e]&&h.slots[e]<0)miss.push_back(e);
        for(int q=0;q<planes;++q)
            h.table[q*E+e]=q%3==1?nullptr:(h.slots[e]>=0?vram.p+h.slots[e]*stride:original.p+e*stride)+16*q;
    }
    for(int k=1;k<batch;++k)before[k]=h;
    old.fill(before);ids.fill(request);
    std::stable_sort(miss.begin(),miss.end(),[&](int a,int b){return active[a]>active[b];});
    auto temperature=[&](int i){return h.owners[i]<0?-1.f:h.heat[h.owners[i]];};
    std::stable_sort(cold.begin(),cold.end(),[&](int a,int b){return temperature(a)<temperature(b);});
    StagePlan wanted;
    std::memset(&wanted,0x33,sizeof(wanted));
    wanted.count=std::min(misses,int(cold.size()));
    Cache after=h;
    for(int j=0;j<wanted.count;++j){
        const int slot=cold[j],e=miss[j],o=h.owners[slot];
        after.owners[slot]=e;
        after.slots[e]=slot;
        if(o>=0)after.slots[o]=-1;
        wanted.dst[j]=vram.p+slot*stride;
        for(int q=0;q<planes;++q){
            wanted.src[j][q]=h.table[q*E+e];
            after.table[q*E+e]=q%3==1?nullptr:wanted.dst[j]+16*q;
            if(o>=0)after.table[q*E+o]=q%3==1?nullptr:original.p+o*stride+16*q;
        }
    }
    if(!pre){
        after.count=n;
        for(int e=0;e<E;++e)if(active[e]){
            after.heat[e]+=1.f;
            for(int q=0;q<planes;++q)expected[G+q*E+e]=after.table[q*E+e];
        }
    }
    ++total[0];total[1]+=touched;total[2]+=misses;
    StageArgs a{};
    a.plan=plan.p+G;a.ids=ids.p;a.assignments=n;a.admits=true;
    a.planes=planes;a.experts=E;a.stats=stats.p;
    a.arena_begin=vram.p;a.arena_end=vram.p+vram.n;
    a.staging=staged.p;a.slot_bytes=stride;
    a.staging_slots=0;
    a.cache.slots=slots;a.cache.slot_base=vram.p;a.cache.slot_bytes=stride;
    for(int q=0;q<planes;++q){
        if(q%3==0&&!pre)a.out[q/3]=out.p+G+q*E;
        a.at[q]=16*q;
        a.cache.bank[q]=q%3==1?nullptr:original.p+16*q;
        a.cache.plane[q]=q%3==1?0:stride;
        a.chunks[q]=q%3==1?0:1;
        a.chunks_per_expert+=a.chunks[q];
    }
    int sequence=0;
    auto reset=[&](){CU(cudaMemcpyAsync(cache.p,old.p,batch*sizeof(Cache),cudaMemcpyDeviceToDevice,s));};
    auto go=[&](char arm){
        auto* v=cache.p+(sequence++%batch);
        a.cache.heat=v->heat;a.cache.routed=&v->count;a.cache.expert_of=v->owners;a.cache.slot_of=v->slots;
        for(int q=0;q<planes;q+=3)a.tables[q/3]=v->table+q*E;
        if(arm=='D')trial_plan_kernel<false,true><<<1,256,0,s>>>(a);
        else stage_plan_kernel<false,true><<<1,256,0,s>>>(a);
        CU(cudaGetLastError());
    };
    const std::string names="ARD";
    for(char arm:names){
        plan.paint(0x33,s);CU(cudaStreamSynchronize(s));
        out.fill(std::vector<Ptr>(out.n,staged.p+3));stats.fill(std::vector<U64>(8,13));
        sequence=0;reset();go(arm);CU(cudaStreamSynchronize(s));
        auto b=plan.get();
        guard(b,0x33);need(!std::memcmp(b.data()+G,&wanted,sizeof(wanted)),"plan order");
        need(out.get()==expected,"table");
        need(stats.get()==total,"stats");
        auto v=cache.get();need(!std::memcmp(&v[0],&after,sizeof(Cache)),"cache");
        need(ids.get()==request,"input");
    }
    if(!ns)return;
    sequence=0;
    std::string label="slots"+std::to_string(slots)+"p"+std::to_string(planes)+"s"+std::to_string(shape)+"a"+std::to_string(n)+"f"+std::to_string(pre);
    const std::string tag=label+","+std::to_string(E)+","+std::to_string(misses)+","+std::to_string(seed);
    race(names,ns,batch,rng,s,tag,go,reset);
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(bool pre:{false,true})for(int shape:{0,1,2,3}){
        for(int slots:{127,192,255,256,257,287,319,359,416,480,512,513,701,927,1001})
            for(int m:{0,1,3,6,8,10,13,16,17,32}){
                const int e=slots<=192?256:slots<=480?512:1024;
                trial(e,slots,shape%2?9:6,m,shape,pre,ns,seed,s);
            }
    }
    CU(cudaStreamDestroy(s));
    std::fprintf(stderr,"PASS independent stable sort, evictions, planes, cache heat and counts, inputs, stats, guards.\n");
    return 0;
}
}
