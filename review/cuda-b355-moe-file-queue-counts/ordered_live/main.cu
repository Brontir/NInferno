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
        CU(cudaStreamEndCapture(s,&graph));size_t n=0;CU(cudaGraphGetNodes(graph,nullptr,&n));need(n==size_t(batch)*(k=='D'?3:2),"graph");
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
void trial(int E,int mode,int stride,int n,int ns,int seed,cudaStream_t s){
    using namespace ninferno::models;
    std::mt19937 rng(seed+mode+stride);
    StageArgs a{};
    std::vector<int> request(n),active(E);
    for(int i=0;i<n;++i){
        int id;
        do{id=rng()%(mode==2?E/4:E);}while(std::find(request.begin()+i/8*8,request.begin()+i,id)!=request.begin()+i);
        request[i]=id;active[id]++;
    }
    FetchLayer layer{};
    layer.slot=stride;
    int live=0;
    for(int q:{0,1,3}){
        layer.at[q]=q==0?0:q==1?stride/2:stride/2+512;
        layer.plane_bytes[q]=q==0?stride/2-16:q==1?256:stride/2-768;
        layer.offset[q]=size_t(E)*live;
        live+=layer.plane_bytes[q];
        a.at[q]=layer.at[q];a.chunks[q]=layer.plane_bytes[q]/16;
        a.chunks_per_expert+=a.chunks[q];
    }
    size_t bytes=size_t(E)*live;
    std::vector<unsigned char> data(bytes);
    for(size_t i=0;i<bytes;i++)data[i]=static_cast<unsigned char>((i*6364136223846793005ull+seed)>>39);
    scratch=std::tmpfile();
    need(scratch&&std::fwrite(data.data(),1,bytes,scratch)==bytes,"file");
    std::fflush(scratch);
    {
        const size_t split=bytes/3+33;
        ExpertFetch fetch({"scratch"},{{0,split,0,0},{split,bytes-split,0,split}},{layer},E,stride,4);
        Buf<int> ids(n);ids.fill(request);
        Buf<unsigned> state(2);state.fill(std::vector<unsigned>(2));
        Buf<unsigned char> plan(sizeof(StagePlan)+2*G),vram(stride*E),resident(stride*E);
        Buf<Ptr> source(E*6),out(E*6);
        std::vector<Ptr> base(6*E);
        std::vector<int> miss;
        for(int e=0;e<E;e++){
            bool held=mode==1&&(e%3);
            if(held)for(int q:{0,1,3})base[q*E+e]=resident.p+e*stride+a.at[q];
            if(active[e]&&!held)miss.push_back(e);
        }
        source.fill(base);
        a.ids=ids.p;a.experts=E;a.assignments=n;
        a.fetch=fetch.device_box();a.fetch_bounce=fetch.device_bounce();a.fetch_state=state.p;
        a.staging=vram.p;a.slot_bytes=stride;a.staging_slots=E;
        a.arena_begin=resident.p;a.arena_end=resident.p+resident.n;
        a.tables[0]=source.p;a.tables[1]=source.p+3*E;
        a.out[0]=out.p;a.out[1]=out.p+3*E;
        a.plan=plan.p+G;
        auto go=[&](char c){
            if(c=='D'){
                file_routes<32><<<32,256,0,s>>>(a);
                file_requests<32><<<1,512,0,s>>>(a);
            }else stage_plan_kernel<true><<<1,256,0,s>>>(a);
            stage_fetch_kernel<<<32,256,0,s>>>(a);CU(cudaGetLastError());
        };
        std::string names="ARD";
        for(char c:names){
            const auto prior=fetch.bytes_read();
            vram.paint(0xba,s);plan.paint(0x33,s);out.fill(std::vector<Ptr>(out.n));
            go(c);CU(cudaStreamSynchronize(s));
            need(fetch.bytes_read()-prior==size_t(live)*miss.size(),"bytes");
            auto got=vram.get();auto tab=out.get();
            guard(plan.get(),0x33);
            auto order=miss;
            if(c!='D')std::stable_sort(order.begin(),order.end(),[&](int i,int j){return active[i]>active[j];});
            need(std::equal(order.begin(),order.end(),fetch.box()->expert),"queue order");
            std::vector<unsigned char> expected(got.size(),0xba);
            auto pointers=base;
            for(int i=0;i<int(order.size());++i)for(int q:{0,1,3}){
                const int e=order[i],size=layer.plane_bytes[q];
                const size_t at=i*stride+a.at[q];
                std::copy_n(data.data()+layer.offset[q]+size*e,size,expected.data()+at);
                pointers[q*E+e]=vram.p+at;
            }
            need(expected==got,"copied bytes and untouched holes");
            for(int e=0;e<E;e++)if(active[e])for(int q=0;q<6;q++)need(tab[q*E+e]==pointers[q*E+e],"expert address");
        }
        auto tag="slot"+std::to_string(stride)+"m"+std::to_string(mode)+","+std::to_string(E)+","+std::to_string(n)+","+std::to_string(seed);
        race(names,ns,1,rng,s,tag,go,[](){});
        Buf<int> asc(miss.size()),priority(miss.size());
        asc.fill(miss);
        std::stable_sort(miss.begin(),miss.end(),[&](int i,int j){return active[i]>active[j];});
        priority.fill(miss);
        auto replay=[&](char c){
            replay_queue<<<1,512,0,s>>>(a,c=='Q'?asc.p:priority.p);
            stage_fetch_kernel<<<32,256,0,s>>>(a);CU(cudaGetLastError());
        };
        race("ARQ",ns,1,rng,s,"ordered"+tag,replay,[](){});
    }
    std::fclose(scratch);
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(int mode:{0,1,2})for(int stride:{131072,524800,2098176})
        trial(stride>1000000?64:stride>500000?256:512,mode,stride,262144,ns,seed,s);
    CU(cudaStreamDestroy(s));
    std::fprintf(stderr,"PASS file-backed readers, exact bytes and holes, mapped requests, guards, held routes, copy addresses.\n");
    return 0;
}
}
