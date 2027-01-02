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
using Header=host_moe::Mailbox;
void trial(int planes,int E,int top,int tokens,int hidden,int share,int divisor,bool admit,int ns,int seed,cudaStream_t s,void* host,void* mapped,int spare=0){
    int n=tokens*top;
    std::mt19937 rng(seed+E+top*17+n+planes);
    constexpr int stride=256;
    int held=admit?top/2:0,slots=E/4;
    Buf<uint8_t> vram(E*stride),original(E*stride),staged(E*stride);
    Buf<Ptr> source(E*planes),out(E*planes+2*G);
    Buf<int> ids(n),owner(E),count(1),pos(E);
    Buf<uint8_t> plan(sizeof(StagePlan)+2*G);
    Buf<unsigned> state(2);
    Buf<float> weights(n),heat(E);
    Buf<U64> stats(8);
    Buf<uint16_t> x(tokens*hidden);
    std::vector<uint16_t> activations(x.n);
    std::vector<float> logits(n);
    std::vector<int> request(n),active(E),miss,shuffle(E),homes(E,-1);
    std::vector<Ptr> base(E*planes),expected(E*planes+2*G,staged.p+3);
    std::vector<U64> total(8,13);
    std::vector<bool> cpu(E);
    for(auto& q:activations)q=uint16_t(rng());
    for(auto& q:logits)q=(int(rng()%2049)-1024)/2048.f;
    std::iota(shuffle.begin(),shuffle.end(),0);
    for(int t=0;t<tokens;++t){
        if(t!=0)std::shuffle(shuffle.begin(),shuffle.begin()+std::max(top,E/divisor),rng);
        for(int i=0;i<top;++i){
            request[t*top+i]=shuffle[i];++active[shuffle[i]];
        }
    }
    for(int e=0;e<held;++e)homes[e]=e;
    StageArgs a{};
    a.plan=plan.p+G;a.ids=ids.p;a.assignments=n;a.admits=admit;
    a.planes=planes;a.experts=E;a.stats=stats.p;
    a.arena_begin=vram.p;a.arena_end=vram.p+vram.n;
    a.staging=staged.p;a.slot_bytes=stride;
    a.staging_slots=slots;a.cache.slots=held+spare;
    a.cache.heat=heat.p;a.cache.routed=count.p;a.cache.expert_of=owner.p;a.cache.slot_of=pos.p;
    a.cache.slot_base=vram.p;a.cache.slot_bytes=stride;
    a.mailbox=mapped;a.x_offset=sizeof(Header);
    a.state=state.p;a.zero=staged.p+staged.n-1;a.pcie_share256=share;a.cpu_min_misses=4;
    a.layer=19;a.top_k=top;a.tokens=tokens;a.hidden=hidden;a.x=x.p;a.weights=weights.p;
    for(int q=0;q<planes;q++){
        if(q%3==0){a.tables[q/3]=source.p+q*E;a.out[q/3]=out.p+G+q*E;}
        a.at[q]=16*q;
        a.cache.bank[q]=q%3==1?nullptr:original.p+16*q;
        a.cache.plane[q]=q%3==1?0:stride;
        a.chunks[q]=q%3==1?0:1;
        a.chunks_per_expert+=a.chunks[q];
    }
    StagePlan wanted;
    std::memset(&wanted,0x33,sizeof(wanted));
    int touched=0;
    for(int e=0;e<E;++e){
        const bool hit=e<held;
        if(active[e]){++touched;if(!hit)miss.push_back(e);}
        for(int q=0;q<planes;++q){
            const auto idx=q*E+e;
            base[idx]=q%3==1?nullptr:(hit?vram.p:original.p)+e*stride+16*q;
            if(active[e])expected[G+idx]=base[idx];
        }
    }
    std::stable_sort(miss.begin(),miss.end(),[&](int a,int b){return active[a]>active[b];});
    size_t entries=0,handed=0;
    const auto bus=miss.size()<4?miss.size():miss.size()*share/256;
    auto newbase=base;
    auto newhomes=homes,newpos=homes;
    int copies=0;
    for(size_t i=0;i<miss.size();++i){
        const int e=miss[i];
        if(i>=bus&&entries+active[e]<=host_moe::kMaxEntries){
            cpu[e]=true;
            entries+=active[e];
            ++handed;
            for(int q=0;q<planes;++q)if(base[q*E+e])expected[G+q*E+e]=a.zero;
        }else if(copies<slots+spare){
            const int j=copies++;
            wanted.dst[j]=j<spare?vram.p+(j+held)*stride:staged.p+(j-spare)*stride;
            if(j<spare){
                newhomes[held+j]=e;
                newpos[e]=held+j;
            }
            for(int q=0;q<planes;++q){
                auto idx=q*E+e;
                wanted.src[j][q]=base[idx];
                if(base[idx]){
                    expected[G+idx]=wanted.dst[j]+16*q;
                    if(j<spare)newbase[idx]=expected[G+idx];
                }
            }
        }
    }
    wanted.count=copies;
    const int sp=admit?0:4;
    ++total[sp];total[sp+1]+=touched;total[sp+2]+=miss.size()-handed;total[sp+3]+=handed;
    source.fill(base);ids.fill(request);weights.fill(logits);x.fill(activations);owner.fill(homes);pos.fill(homes);
    const auto bytes=sizeof(Header)+2*activations.size()+128;
    std::vector<uint8_t> oracle(bytes,0x51);
    Header header;
    std::memset(&header,0x51,sizeof header);
    header.layer=19;header.tokens=tokens;header.entries=entries;
    if(entries){
        header.seq=97;
        int j=0;
        for(int i=0;i<n;++i)if(cpu[request[i]]){
            header.token[j]=i/top;header.weight[j]=logits[i];header.expert[j++]=request[i];
        }
        need(j==entries,"capacity");
        std::memcpy(oracle.data()+sizeof(Header),activations.data(),activations.size()*2);
    }
    std::memcpy(oracle.data(),&header,sizeof header);
    std::string names="ARD";
    auto go=[&](char arm){
        if(arm=='D' && n>=32) {
            if(admit)trial_plan_kernel<false,true,true><<<1,256,0,s>>>(a);
            else trial_plan_kernel<false,false,true><<<1,256,0,s>>>(a);
        } else {
            if(admit)stage_plan_kernel<false,true><<<1,256,0,s>>>(a);
            else stage_plan_kernel<false,false><<<1,256,0,s>>>(a);
        }
        CU(cudaGetLastError());
    };
    for(char arm:names){
        source.fill(base);owner.fill(homes);pos.fill(homes);
        plan.paint(0x33,s);CU(cudaStreamSynchronize(s));
        out.fill(std::vector<Ptr>(out.n,staged.p+3));stats.fill(std::vector<U64>(8,13));
        heat.fill(std::vector<float>(E,0));count.fill({0});state.fill({96,16});
        std::memset(host,0x51,bytes);
        go(arm);CU(cudaStreamSynchronize(s));
        auto b=plan.get();
        guard(b,0x33);
        need(!std::memcmp(b.data()+G,&wanted,sizeof(wanted)),"plan order");
        need(!std::memcmp(host,oracle.data(),bytes),"mailbox");
        need(out.get()==expected,"table");
        need(stats.get()==total,"stats");
        need(source.get()==newbase&&ids.get()==request&&owner.get()==newhomes&&pos.get()==newpos,"input");
        need(state.get()==std::vector<unsigned>({entries?97u:96u,entries?97u:0u}),"stamp");
        need(count.get()[0]==(admit?n:0),"iterations");
        auto h=heat.get();for(int i=0;i<E;++i)need(h[i]==float(admit&&active[i]),"heat");
    }
    if(!ns)return;
    std::string label="box"+std::to_string(planes)+"k"+std::to_string(top)+"e"+std::to_string(E)+"p"+std::to_string(share)+"d"+std::to_string(divisor)+"c"+std::to_string(admit)+"a"+std::to_string(entries)+"m"+std::to_string(miss.size());
    const std::string tag=label+","+std::to_string(hidden)+","+std::to_string(tokens)+","+std::to_string(seed);
    race(names,ns,8,rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    void* host,*mapped;
    CU(cudaHostAlloc(&host,512*1024,cudaHostAllocMapped));CU(cudaHostGetDevicePointer(&mapped,host,0));
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(bool admit:{false,true}){
        for(int share:{0,64,256})for(int t:{1,3,7,16})for(int d:{1,16})for(int h:{769,1540,7168}){
            trial(9,256,12,t,h,share,d,admit,0,seed,s,host,mapped);
            if(admit)trial(6,256,12,t,h,share,d,admit,0,seed,s,host,mapped,7);
        }
        for(int E:{64,128,256,384,512})for(int k:{4,8,10,16,32})for(int t:{2,5,8,11,13,16})
        for(int d:{1,8})for(int h:{2048,2816,5120}){
            int share=(k+t)%4==0?0:(k+t)%4==1?56:(k+t)%4==2?112:256;
            trial((k+t)%2==0?6:9,E,k,t,h,share,d,admit,ns,seed,s,host,mapped);
        }
    }
    CU(cudaFreeHost(host));CU(cudaStreamDestroy(s));
    std::fprintf(stderr,"PASS mapped activation, sequence, entries, plan, tables, stats, heat and CPU capacity.\n");
    return 0;
}
}
