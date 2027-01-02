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
        CU(cudaStreamEndCapture(s,&graph));size_t n=0;CU(cudaGraphGetNodes(graph,nullptr,&n));need(n==size_t(batch)*(k=='A'||k=='R'?1:2),"graph");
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
using Ptr=const uint8_t*;using U64=unsigned long long;
void trial(int planes,int E,int held,int n,int slots,bool collect,bool cache,int ns,int seed,cudaStream_t s,bool checkonly,int mode=0,int width=32,int picks=0){
    std::mt19937 rng(seed+E+held*17+n+planes);
    const int stride=checkonly?524288:256;
    using Box=ninferno::ops::host_moe::FetchBox;
    Box* host{};Box* box{};
    CU(cudaHostAlloc((void**)&host,sizeof(Box),cudaHostAllocMapped));
    CU(cudaHostGetDevicePointer((void**)&box,host,0));
    Buf<unsigned> state(2);
    Buf<uint8_t> vram(E*stride),original(E*stride),staged(E*stride);
    Buf<Ptr> source(E*planes),out(E*planes+2*G);
    Buf<int> ids(n);
    Buf<uint8_t> plan(sizeof(StagePlan)+2*G);
    Buf<U64> stats(8);
    std::vector<int> request(n),active(E),miss;
    std::vector<Ptr> base(E*planes),expected(E*planes+2*G,staged.p+3);
    std::vector<U64> total(8,13);
    std::vector<bool> resident(E);
    int top=std::min(E,picks?picks:planes==6?8:16);
    std::vector<int> chosen(E,-1);
    for(int i=0;i<n;++i){
        auto& q=request[i];
        const int pool=mode==3?top:mode==4?32:mode==5?33:mode==6?64:mode==7?127:mode==8?128:E;
        do{
            q=mode==2?i%E:mode==1&&i%2?(rng()%16):rng()%pool;
        }while(chosen[q]==i/top);
        chosen[q]=i/top;
        ++active[q];
    }
    StageArgs a{};
    a.plan=plan.p+G;a.ids=ids.p;a.assignments=n;a.admits=!cache&&n<32;
    a.planes=planes;a.experts=E;a.stats=collect?stats.p:nullptr;
    a.arena_begin=vram.p;a.arena_end=vram.p+vram.n;
    a.staging=staged.p;a.slot_bytes=stride;
    a.staging_slots=E;
    a.fetch=box;a.fetch_state=state.p;a.fetch_bounce=original.p;
    a.layer=5;
    a.cache.slots=cache?E:0;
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
        const bool hit=int(rng()%100)<held;
        resident[e]=hit;
        if(active[e]){++touched;if(!hit)miss.push_back(e);}
        for(int q=0;q<planes;++q){
            const auto idx=q*E+e;
            base[idx]=q%3==1||!hit?nullptr:vram.p+e*stride+16*q;
            if(active[e])expected[G+idx]=base[idx];
        }
    }
    std::stable_sort(miss.begin(),miss.end(),[&](int a,int b){return active[a]>active[b];});
    wanted.count=int(miss.size());
    if(collect){const int j=a.admits?0:4;++total[j];total[j+1]+=touched;total[j+2]+=miss.size();}
    source.fill(base);ids.fill(request);
    std::string names="ARBDV";
    auto go=[&](char arm){
        auto first=[&]<int N>(){
            file_routes<N><<<N,256,0,s>>>(a);
            file_requests<N><<<1,512,0,s>>>(a);
        };
        if(arm=='B')first.template operator()<16>();
        else if(arm=='D')first.template operator()<32>();
        else if(arm=='V')first.template operator()<64>();
        else stage_plan_kernel<true><<<1,256,0,s>>>(a);
        CU(cudaGetLastError());
    };
    for(char arm:names){
        const unsigned prev=checkonly?~0u:12u;
        const unsigned seq=checkonly?1u:13u;
        std::memset(host,0,sizeof(Box));
        host->progressive=collect;
        for(auto& ticket:host->ready)ticket.seq=57;
        state.fill(std::vector<unsigned>{prev,prev});
        auto order=miss;
        if(arm!='A'&&arm!='R')std::sort(order.begin(),order.end());
        for(int i=0;i<wanted.count;++i){
            const int e=order[i];
            wanted.dst[i]=staged.p+i*stride;
            for(int q=0;q<planes;q++){
                wanted.src[i][q]=q%3==1?nullptr:original.p+i*stride+16*q;
                expected[G+q*E+e]=q%3==1?nullptr:staged.p+i*stride+16*q;
            }
        }
        plan.paint(0x33,s);CU(cudaStreamSynchronize(s));
        out.fill(std::vector<Ptr>(out.n,staged.p+3));stats.fill(std::vector<U64>(8,13));
        go(arm);CU(cudaStreamSynchronize(s));
        auto bytes=plan.get();
        guard(bytes,0x33);
        StagePlan got;
        std::memcpy(&got,bytes.data()+G,sizeof(got));
        need(got.count==wanted.count,"count");
        for(int t=0;t<got.count;++t){
            need(got.dst[t]==wanted.dst[t],"destination");
            for(int q=0;q<planes;q++)need(got.src[t][q]==wanted.src[t][q],"plane");
        }
        auto actual=state.get();
        if(got.count){
            int parts=checkonly?2:1;
            need(actual[0]==seq&&actual[1]==seq&&host->seq==seq&&host->layer==5&&host->count==got.count,"sequence");
            need(got.parts==(collect?parts:1)&&host->parts==parts,"parts");
            need(std::equal(order.begin(),order.end(),host->expert),"mailbox");
            if(checkonly)for(auto& x:host->ready)need(x.seq==0,"reset");
        }else need(actual[0]==prev&&!actual[1]&&!host->seq,"no request");
        need(out.get()==expected,"table");
        need(stats.get()==total,"stats");
        need(source.get()==base&&ids.get()==request,"input");
    }
    if(checkonly){CU(cudaFreeHost(host));return;}
    std::string label="p"+std::to_string(planes)+"s"+std::to_string(mode)+"w"+std::to_string(width)+"h"+std::to_string(held);
    const std::string tag=label+","+std::to_string(E)+","+std::to_string(n)+","+std::to_string(seed);
    race(names,ns,8,rng,s,tag,go,[](){});CU(cudaFreeHost(host));
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(int e:{8,33,65})for(int held:{0,100})for(bool stats:{false,true})
        trial(6,e,held,32769,e,stats,true,ns,seed,s,true,0,16);
    for(int e:{128,256,512})for(int held:{0,60})for(int mode:{0,3}){
        for(int n:{16384,32768,65536,131072,262144}){
            trial(n>=131072?9:6,e,held,n,e,true,held>0,ns,seed,s,false,mode,0,8);
        }
    }
    CU(cudaStreamDestroy(s));
    std::fprintf(stderr,"PASS mapped mailbox, exact IDs per arm, bounce and copy addresses, tables, counters, guards, ticket reset.\n");
    return 0;
}
}
