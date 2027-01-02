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
template<int C>
void consume(int width,int n,int tokens,int ns,int seed,cudaStream_t s,bool exact){
    std::mt19937 rng(seed+width+n+tokens+C);
    const int blocks=width/256,sms=device_class().sms;
    int l2{},clk{},mem{},bus{};
    CU(cudaDeviceGetAttribute(&l2,cudaDevAttrL2CacheSize,0));
    CU(cudaDeviceGetAttribute(&clk,cudaDevAttrClockRate,0));
    CU(cudaDeviceGetAttribute(&mem,cudaDevAttrMemoryClockRate,0));
    CU(cudaDeviceGetAttribute(&bus,cudaDevAttrGlobalMemoryBusWidth,0));
    const auto board=wide_board(sms,l2,double(mem)*bus/4,clk);
    auto grid=wide_grid(n,blocks,tokens,board,C);
    grid.ahead=kAsksAhead<Q45K<4>>&&wide_asks_ahead(grid,sms);
    grid.under=pdl::supported()&&wide_begins_under(grid,tokens,sms);
    grid.early=grid.under?wide_early_ctas(tokens,sms):0;
    const auto layout=wide_planes(grid);
    const auto launch=wide_collect_launch(grid,sms);
    const int ctas=wide_prepare_ctas(wide_unit_tokens(tokens,C));
    const int flags=layout.flags/4;
    Buf<uint8_t> values(layout.values),weights(n*blocks*144);
    Buf<uint4> partial(std::max<size_t>(1,layout.sums/16));
    Buf<unsigned> signals(std::max(1,flags));
    Buf<float> scales(layout.scales/4);
    Buf<BF> x(tokens*width),out(n*tokens+2*G);
    auto samples=input(tokens*width,width,rng,false);
    if(exact)for(auto& u:samples)u=__float2bfloat16_rn(.25f);
    x.fill(samples);
    std::vector<uint8_t> quant(weights.n,0x11);
    if(!exact)for(auto&u:quant)u=rng()&255;
    for(int i=0;i<n*blocks;++i){
        auto* p=quant.data()+144*i;
        p[0]=p[2]=0;p[1]=exact?0x2c:0x18;p[3]=exact?0:0x19;
        if(exact)for(int j=4;j<16;++j)p[j]=j>=8&&j<12?0:1;
    }
    weights.fill(quant);
    Activation a{values.p,scales.p,partial.p,signals.p};
    CallArgs<false> args{};
    args.k=width;args.ldx=width;args.tokens=tokens;args.rows=n;args.x=x.p;args.codes=weights.p;
    args.out[0]=out.p+G;args.segment_end[0]=n;args.ld[0]=n;
    constexpr auto order=WideOrder::Halves;
    const auto stock=wide_prepare_kernel<order>;
    const auto picked=packet_steps(width,ctas,sms);
    const auto trial=!picked?stock:picked==2?wide_packet_kernel<order,2>:wide_packet_kernel<order,4>;
    const auto gemm=wide_kernel<Q45K<4>,C,CallArgs<false>>;
    const auto collect=launch.groups==1?wide_collect_kernel<C,CallArgs<false>,1>:wide_collect_kernel<C,CallArgs<false>>;
    const auto prepare=[&](auto f,int smem){
        if(smem)CU(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));
        CU(cudaFuncSetAttribute(f,cudaFuncAttributePreferredSharedMemoryCarveout,grid.under?kCarveout:int(cudaSharedmemCarveoutDefault)));
    };
    prepare(stock,kPrepareMost);prepare(trial,kPrepareMost);prepare(gemm,kWideOutputBytes);prepare(collect,0);
    auto go=[&](char c){
        CU(pdl::launch_dependent({dim3(ctas),dim3(kPrepareThreads),size_t(prepare_shared(width)),s},c=='B'?trial:stock,static_cast<const BF*>(x.p),width,width,tokens,C,a,flags,ctas));
        CU(pdl::launch({dim3(grid.ctas()),dim3(kWideThreads),kWideOutputBytes,s},grid.under,false,gemm,args,a,grid));
        if(grid.collectors())CU(pdl::launch_dependent({dim3(launch.ctas),dim3(launch.warps*32),kWideOutputBytes,s},collect,args,a,grid));
    };
    const std::string label=std::string(picked?"chain":"oldchain")+(grid.under?"U":"P")+"C"+std::to_string(C)+"N"+std::to_string(n)+","+std::to_string(width)+","+std::to_string(tokens)+","+std::to_string(seed);
    std::string names="ARB";
    std::vector<BF> ref;
    for(auto c:names){
        const unsigned mark=c=='A'?0xa5:0x5a;
        out.paint(mark,s);go(c);
        auto h=out.get();guard(h,mark);
        if(c=='A')ref=h;
        else need(!std::memcmp(ref.data()+G,h.data()+G,n*tokens*2),"chain output");
        if(exact)for(int i=0;i<n*tokens;++i)need(__bfloat162float(h[i+G])==width/64.f,"constant Q4_K");
    }
    if(!exact)race(names,ns,8,rng,s,label,go,[](){});
}

int source(WideOrder order,int c,int step,int offset){
    int g=step/4,i=step%4;
    switch(order){
        case WideOrder::Halves:return c*64+(i/2)*32+g*8+(i%2)*4+offset;
        case WideOrder::Quarters:return c/2*128+i*32+c%2*16+g*4+offset;
        case WideOrder::Eighths:return c/2*128+(g%2)*32+(i/2)*64+c%2*16+g/2*8+i%2*4+offset;
        case WideOrder::Nibbles:return c*64+g/2*32+i/2*16+g%2*8+i%2*4+offset;
        case WideOrder::Pairs:return c*64+g/2*32+g%2*8+i*2+offset/2+offset%2*16;
        case WideOrder::Straight:return c*64+step*4+offset;
        case WideOrder::Lines:return g*64+c*16+i*4+offset;
    }
    throw std::runtime_error("order");
}
template<WideOrder Order,bool Short=false>
void trial(int k,int tokens,int columns,int ns,int seed,cudaStream_t s,bool poison){
    const int padded=(k+255)/256*256;
    const int ldx=k+(poison?8:0);
    const int rows=wide_unit_tokens(tokens,columns);
    const int ctas=wide_prepare_ctas(rows);
    const int extra=4*columns*16;
    const int flags=tokens%3?rows*16+19:0;
    std::mt19937 rng(seed+k+tokens);
    Buf<BF> x(tokens*ldx);
    Buf<uint16_t> y(rows*padded+extra+2*G);
    Buf<float> scales(rows+2*G);
    Buf<unsigned> signals(flags+2*G);
    auto h=input(tokens*ldx,ldx,rng,poison);
    x.fill(h);
    Activation a{reinterpret_cast<uint8_t*>(y.p+G),scales.p+G,nullptr,flags?signals.p+G:nullptr};
    const auto pick=[&](char c){
        if(c!='B'||!packet_steps(k,ctas,device_class().sms))return wide_prepare_kernel<Order,Short>;
        if(padded<=2048)return wide_packet_kernel<Order,2>;
        return wide_packet_kernel<Order,4>;
    };
    auto go=[&](char c){
        CU(pdl::launch_dependent({dim3(ctas),dim3(kPrepareThreads),size_t(prepare_shared(k)),s},pick(c),static_cast<const BF*>(x.p),ldx,k,tokens,columns,a,flags,ctas));
    };
    bool under=k>=1024&&ctas<=device_class().sms&&pdl::supported();
    const std::string tag=std::string(packet_steps(k,ctas,device_class().sms)?"active":"control")+(under?"U":"P")+"O"+std::to_string(int(Order))+"C"+std::to_string(columns)+","+std::to_string(k)+","+std::to_string(tokens)+","+std::to_string(seed);
    const std::string names="ARB";
    std::vector<uint16_t> ref;std::vector<float> factors;
    for(char c:names){
        const unsigned mark=c=='A'?0xa5:0x5a;
        y.paint(mark,s);scales.paint(mark,s);signals.paint(mark,s);
        CU(cudaFuncSetAttribute(pick(c),cudaFuncAttributePreferredSharedMemoryCarveout,under?kCarveout:int(cudaSharedmemCarveoutDefault)));
        if(prepare_shared(k)>49152)CU(cudaFuncSetAttribute(pick(c),cudaFuncAttributeMaxDynamicSharedMemorySize,kPrepareMost));
        go(c);auto out=y.get();auto f=scales.get();auto g=signals.get();guard(out,mark);guard(f,mark);guard(g,mark);
        for(int i=0;i<flags;++i)need(g[i+G]==0,"flags");
        for(int i=0;i<extra;++i)need(out[G+rows*padded+i]==mark*257U,"spare");
        for(int i=tokens;i<rows;++i)need(std::bit_cast<unsigned>(f[G+i])==mark*0x01010101U,"scale tail");
        if(c=='A'){ref=out;factors=f;}
        else if(std::memcmp(out.data()+G,ref.data()+G,rows*padded*2)||std::memcmp(f.data()+G,factors.data()+G,tokens*4))throw std::runtime_error("bytes "+tag+" "+c);
    }
    if(!poison)for(int t=0;t<rows;++t){
        if(t>=8&&t<tokens-1&&t%113)continue;
        float m=0x1p-100f;
        if(t<tokens)for(int i=0;i<k;++i)m=std::max(m,std::abs(__bfloat162float(h[t*ldx+i])));
        const float sc=std::ldexp(float(std::bit_ceil(unsigned(padded))),std::ilogb(m)-6);
        if(t<tokens)need(sc==factors[G+t],"oracle scale");
        for(int i=0;i<padded/16;++i)for(int c=0;c<4;++c)for(int j=0;j<4;++j){
            int src=i/16*256+source(Order,c,i%16,j);
            int dst=t/columns*columns*padded+i*columns*16+t%columns/16*256+t%8*32+c*8+t%16/8*4+j;
            float v=src<k&&t<tokens?__bfloat162float(h[t*ldx+src])/sc:0.f;
            const auto hv=__float2half_rn(v);uint16_t bits=0;std::memcpy(&bits,&hv,2);
            if(bits!=ref[G+dst])throw std::runtime_error("oracle value "+tag);
        }
    }
    if(ns)race(names,ns,std::clamp(8388608/(padded*rows),2,32),rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    const auto run=[&]<WideOrder O>(){
        for(int c:{32,64,96}){
            for(int k:{768,1024,1280,1792,2048,2304,2816,3328,3584,3840,4096,4352}){
                trial<O>(k,19,c,0,seed,s,true);
                for(int t:{23,72,117,device_class().sms*3,device_class().sms*4+7})trial<O>(k,t,c,ns,seed,s,false);
            }
            if constexpr(O==WideOrder::Nibbles||O==WideOrder::Straight||O==WideOrder::Lines){
                for(int k:{960,1088,1600,1984,2240,3008,3904,4032,4160})for(int t:{49,108})trial<O,true>(k,t,c,ns,seed,s,false);
            }
        }
    };
    run.template operator()<WideOrder::Straight>();
    run.template operator()<WideOrder::Halves>();
    run.template operator()<WideOrder::Pairs>();
    run.template operator()<WideOrder::Quarters>();
    run.template operator()<WideOrder::Eighths>();
    run.template operator()<WideOrder::Nibbles>();
    run.template operator()<WideOrder::Lines>();
    const auto link=[&]<int C>(){
        for(int k:{1024,2048,2816,3840,4096})for(int n:{1024,4096})for(int t:{32,83,128}){
            if(n==1024&&t==83)consume<C>(k,n,t,ns,seed,s,true);
            consume<C>(k,n,t,ns,seed,s,false);
        }
    };
    link.template operator()<32>();link.template operator()<64>();link.template operator()<96>();
    CU(cudaStreamDestroy(s));
    std::fprintf(stderr,"PASS wide preparation, seven layouts, padding, flags, spare bytes, finite CPU oracle, poison and Q4_K projection.\n");
    return 0;
}
}
