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
namespace ninferno::ops::detail::generic::wide::probe {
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
        CU(cudaStreamEndCapture(s,&graph));size_t n=0;CU(cudaGraphGetNodes(graph,nullptr,&n));need(n>=size_t(batch)&&n<=size_t(batch)*3,"graph");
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
        return ninferno::ops::detail::generic::wide::probe::run(std::stoi(argv[1]),std::stoi(argv[2]));
    }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}

namespace ninferno::ops::detail::generic::wide::probe {
template<int C,bool Gated>
void trial(int blocks,int n,int tokens,int mode,int ns,int seed,cudaStream_t s,const WideBoard& board){
    using Args=CallArgs<Gated>;
    std::mt19937 rng(seed+n+tokens+C);
    const auto g=wide_grid(Gated?(n+7)/8*16:n,blocks,tokens,board,C);
    if(!g.collectors())return;
    const auto launch=wide_collect_launch(g,board.sms);
    const int readers=g.collectors()*(C/16);
    const int warps=std::min(8,(readers+board.sms-1)/board.sms);
    const int ctas=(readers+warps-1)/warps;
    Buf<uint4> partial(wide_planes(g).sums/16);
    Buf<BF> output(n*tokens+2*G),backup(n*tokens+2*G);
    Buf<float> scales(wide_planes(g).scales/4);
    std::vector<uint4> chunks(partial.n);
    auto h=input(output.n,n,rng,false);
    std::vector<float> factors(scales.n,1.f);
    auto value=[&](){return mode==0?0x30003000U:mode==3?unsigned(rng()):0x1c001c00U|unsigned(rng()&0x83ff83ff);};
    auto unit=[&](){return mode==0?0x3f800000U:unsigned(119+rng()%17)<<23;};
    for(size_t i=0;i<partial.n;++i){
        if(i/kWideThreads%wide_sum_chunks(C)==C/8)chunks[i]=make_uint4(unit(),unit(),unit(),unit());
        else chunks[i]=make_uint4(value(),value(),value(),value());
    }
    if(mode!=0)for(auto&f:factors)f=std::ldexp(1.f,int(rng()%13)-8);
    scales.fill(factors);partial.fill(chunks);backup.fill(h);
    Activation a{nullptr,scales.p,partial.p,nullptr};
    Args args{};
    args.k=blocks*256;args.rows=n;args.tokens=tokens;args.add_residual=mode==2&&!Gated;
    args.out[0]=output.p+G;args.segment_end[0]=n;args.ld[0]=n;
    auto reset=[&](){CU(cudaMemcpyAsync(output.p,backup.p,output.n*2,cudaMemcpyDeviceToDevice,s));};
    const auto stock=launch.groups==1?wide_collect_kernel<C,Args,1>:wide_collect_kernel<C,Args>;
    const auto striped=wide_collect_kernel<C,Args,C/16>;
    const auto extra=wide_collect_extra<C,Args,C/16>;
    bool under=pdl::supported()&&wide_begins_under(g,tokens,board.sms);
    for(auto fn:{stock,striped,extra})CU(cudaFuncSetAttribute(fn,cudaFuncAttributePreferredSharedMemoryCarveout,under?kCarveout:int(cudaSharedmemCarveoutDefault)));
    const auto go=[&](char c){
        const bool changed=c!='A'&&c!='R';
        const auto fn=!changed?stock:c=='D'?striped:extra;
        CU(pdl::launch_dependent({dim3(changed?ctas:launch.ctas),dim3((changed?warps:launch.warps)*32),kWideOutputBytes,s},fn,args,a,g));
    };
    const auto name=std::string(Gated?"gate":mode==2?"add":"store")+"C"+std::to_string(C)+"N"+std::to_string(n)+"W"+std::to_string(warps)+"R"+std::to_string(readers<=8*board.sms);
    const auto tag=name+","+std::to_string(blocks*256)+","+std::to_string(tokens)+","+std::to_string(seed);
    const std::string names="ARDB";
    std::vector<BF> ref;
    for(char c:names){
        reset();go(c);auto y=output.get();
        if(c=='A')ref=y;
        else need(!std::memcmp(y.data(),ref.data(),2*output.n),"output");
        if(mode==0&&!Gated)for(int t=0;t<tokens;++t)for(int i=0;i<n;++i){
            const int z=t*n+i+G;
            const auto v=(i/kWideRows*g.column_units+t/C)<g.whole?h[z]:__float2bfloat16_rn(g.parts*.125f);
            need(!std::memcmp(&v,&y[z],2),"constant");
        }
        need(!std::memcmp(h.data(),y.data(),2*G)&&!std::memcmp(h.data()+G+n*tokens,y.data()+G+n*tokens,2*G),"guard");
    }
    if(ns)race(names,ns,16,rng,s,tag,go,reset);
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    int l2{},clk{},mem{},bus{};
    CU(cudaDeviceGetAttribute(&l2,cudaDevAttrL2CacheSize,0));
    CU(cudaDeviceGetAttribute(&clk,cudaDevAttrClockRate,0));
    CU(cudaDeviceGetAttribute(&mem,cudaDevAttrMemoryClockRate,0));
    CU(cudaDeviceGetAttribute(&bus,cudaDevAttrGlobalMemoryBusWidth,0));
    const auto board=wide_board(device_class().sms,l2,double(mem)*bus/4,clk);
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    const auto go=[&]<int C,bool Gated>(){
        for(int p:{4,8,11,15,16,24,32,60}){
            for(int t:{17,49,84,137})for(int m:{0,3})trial<C,Gated>(p,521,t,m,0,seed,s,board);
            for(int n:{256,512,1024,2048,3584,4096})for(int t:{24,48,83,128,193})
                trial<C,Gated>(p,n,t,n==2048?2:1,ns,seed,s,board);
        }
    };
    go.template operator()<64,false>();go.template operator()<96,false>();
    go.template operator()<64,true>();go.template operator()<96,true>();
    CU(cudaStreamDestroy(s));
    std::fprintf(stderr,"PASS stock bytes, guards, exact constant sums, exceptional half values.\n");
    return 0;
}
}
