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
        DeviceClass d{};d.major=p.major;d.minor=p.minor;d.sms=p.multiProcessorCount;d.l2_bytes=p.l2CacheSize;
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
template<class T>struct Buf{
    T*p{};size_t n;
    explicit Buf(size_t n):n(n){CU(cudaMalloc(&p,n*sizeof(T)));}
    ~Buf(){cudaFree(p);}
    void fill(const std::vector<T>&h){need(h.size()<=n,"overflow");CU(cudaMemcpy(p,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));}
    void paint(int c,cudaStream_t s){CU(cudaMemsetAsync(p,c,n*sizeof(T),s));}
    auto get()const{std::vector<T>r(n);CU(cudaMemcpy(r.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return r;}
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
        CU(cudaStreamEndCapture(s,&graph));size_t n=0;CU(cudaGraphGetNodes(graph,nullptr,&n));need(n==2*size_t(batch),"graph");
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
        std::fprintf(stderr,"%s sm%d%d sms %d L2 %d\n",p.name,p.major,p.minor,p.multiProcessorCount,p.l2CacheSize);
        if(p.major*10+p.minor!=NINFERNO_BUILD_ARCH)return 3;
        return ninferno::ops::detail::moe::probe::run(std::stoi(argv[1]),std::stoi(argv[2]));
    }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}

namespace ninferno::ops::detail::moe::probe {
constexpr int E=256,F=512,H=2048,top=8;
using C=wide::Q3K;
struct Bank {
    static constexpr int blocks=E*2*F*(H/256);
    Buf<uint8_t> codes{size_t(blocks)*96},high{size_t(blocks)*12},scales{size_t(blocks)*2};
    void init(bool one,int seed){
        std::mt19937 rng(seed);
        std::vector<uint8_t> scratch(codes.n);
        if(one){
            std::fill(scratch.begin(),scratch.end(),0x55);
            for(size_t p=0;p<scratch.size();p+=96)std::fill_n(scratch.begin()+p,32,0xff);
        }else for(auto&v:scratch)v=uint8_t(rng());
        codes.fill(scratch);scratch.resize(high.n);
        if(one){
            std::fill(scratch.begin(),scratch.end(),0x11);
            for(size_t p=8;p<scratch.size();p+=12)std::fill_n(scratch.begin()+p,4,0xaa);
        }else for(auto&v:scratch)v=uint8_t(rng());
        high.fill(scratch);scratch.resize(scales.n);
        for(size_t p=0;p<scratch.size();p+=2){
            scratch[p]=one?0:uint8_t(rng());
            scratch[p+1]=one?0x3c:0x0c+rng()%8;
        }
        scales.fill(scratch);
        CU(cudaDeviceSynchronize());
    }
};
void trial(Bank& w,int tokens,bool skew,int ns,int seed,cudaStream_t s,bool one){
    std::mt19937 rng(seed+tokens+skew);
    const int slots=tokens*top;
    const int width=slots<=kMoeNarrowTileSlots*E?16:slots<=kMoeMiddleTileSlots*E?32:64;
    const int jobs=max_jobs(slots,E,width);
    std::vector<std::vector<int>> by(E);
    for(int t=0;t<tokens;++t){
        int seen[top];
        for(int i=0;i<top;++i){
            int expert;
            do{expert=rng()%((skew&&rng()%2)?64:E);}while(std::find(seen,seen+i,expert)!=seen+i);
            seen[i]=expert;by[expert].push_back(t);
        }
    }
    std::vector<int> ee,bb,cc,ids;
    for(int e=0;e<E;++e)for(int j=0;j<int(by[e].size());j+=width){
        const int count=std::min(width,int(by[e].size())-j);
        ee.push_back(e);cc.push_back(count);bb.push_back(int(ids.size()));
        ids.insert(ids.end(),by[e].begin()+j,by[e].begin()+j+count);
    }
    need(ids.size()==size_t(slots)&&int(ee.size())<=jobs,"assignments");
    Buf<int> experts(jobs),counts(jobs),begins(jobs),total(1),map(slots);
    experts.fill(ee);begins.fill(bb);counts.fill(cc);total.fill({int(ee.size())});map.fill(ids);
    Buf<BF> inputRow(size_t(tokens)*H),out(size_t(slots)*F+2*G);
    auto h=input(inputRow.n,H,rng,false);
    if(one)for(int i=0;i<tokens*H;++i)h[i]=__float2bfloat16_rn((i%H)==0?1.f:0.f);
    inputRow.fill(h);
    Buf<uint16_t> packed(inputRow.n+2*G);
    Buf<float> scales(tokens+2*G);
    CU(cudaDeviceSynchronize());
    GemmArgs a{};a.tokens=tokens;a.w.k=H;a.w.groups_per_row=H/256;
    a.w.codes=w.codes.p;a.w.high=w.high.p;a.w.scales=w.scales.p;
    a.x=inputRow.p;a.ldx=H;a.rows=F;a.expert_rows=2*F;a.ldo=F;a.row_step=1;a.sub_tiles=1;
    a.table_experts=E;a.up_offset=F;a.packed_token=map.p;
    a.job_expert=experts.p;a.job_begin=begins.p;a.job_count=counts.p;a.job_total=total.p;
    a.out_bf16=out.p+G;
    const bool resident=use_superblock_pack(H/256,tokens,device_class().l2_bytes);
    const dim3 grid(2*F/generic::kWideRows,jobs);
    auto go=[&](char arm){
        auto* values=reinterpret_cast<uint8_t*>(packed.p+G);
        if(arm=='D'&&resident){
            CU(pdl::launch({dim3(tokens),dim3(H/8),0,s},false,false,prepare_superblocks<C>,static_cast<const BF*>(a.x),H,H,values,scales.p+G));
        }else{
            CU(pdl::launch({dim3((tokens+3)/4),dim3(128),unsigned(4*H*2),s},false,false,moe_wide_prepare<C>,static_cast<const BF*>(a.x),H,H,tokens,values,scales.p+G));
        }
        if(jobs<=2*E){
            if(arm=='V')proposed::launch_tile<C,Stage::GateUp,false,true>(a,values,scales.p+G,grid,s);
            else launch_tile<C,Stage::GateUp,false,true>(a,values,scales.p+G,grid,s);
        }else launch_tile<C,Stage::GateUp,false,false>(a,values,scales.p+G,grid,s);
    };
    const std::string names=resident?"ARDV":"ARFV";
    std::vector<BF> base;std::vector<uint16_t> ref;std::vector<float> factors;
    for(char arm:names){
        const unsigned marker=arm=='A'?0xa5:0x5a;
        out.paint(marker,s);scales.paint(marker,s);packed.paint(marker,s);go(arm);CU(cudaStreamSynchronize(s));
        auto y=out.get();auto b=packed.get();auto u=scales.get();
        guard(y,marker);guard(b,marker);guard(u,marker);
        if(arm=='A'){
            base=y;ref=b;factors=u;
            for(size_t i=G;i<y.size()-G;++i){
                auto v=__bfloat162float(y[i]);
                need(std::isfinite(v),"finite");
                if(one)need(v==__bfloat162float(__float2bfloat16_rn(float(1./(1.+std::exp(-1.))))),"dyadic gate");
            }
            for(int row=0;row<tokens;row+=std::max(1,tokens/9)){
                float most=0x1p-100f;
                for(int l=0;l<H;++l)most=std::max(most,std::abs(__bfloat162float(h[row*H+l])));
                float f=std::ldexp(float(H),std::ilogb(most)-6);
                need(u[G+row]==f,"oracle scale");
                for(int i=0;i<H;++i){
                    int col=(i/8)%4,step=(i/32)%8*2+(i/4)%2;
                    int at=(i/256)*256+128*(col/2)+32*(step%4)+16*(col%2)+4*(step/4)+i%4;
                    auto half=__float2half_rn(__bfloat162float(h[row*H+at])/f);
                    uint16_t bits;std::memcpy(&bits,&half,2);need(b[G+row*H+i]==bits,"oracle packed");
                }
            }
        }else{
            need(!std::memcmp(y.data()+G,base.data()+G,size_t(slots)*F*2),"gate");
            need(!std::memcmp(b.data()+G,ref.data()+G,inputRow.n*2),"copy");
            need(!std::memcmp(u.data()+G,factors.data()+G,4*tokens),"scales");
        }
    }
    need(!std::memcmp(inputRow.get().data(),h.data(),inputRow.n*2),"input");
    if(one)return;
    std::string tag=(skew?"skew,":"uniform,")+std::to_string(H)+","+std::to_string(tokens)+","+std::to_string(seed);
    race(names,ns,1,rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    Bank w;w.init(true,seed);trial(w,67,false,ns,seed,s,true);trial(w,426,true,ns,seed,s,true);
    w.init(false,seed);
    for(bool skew:{false,true})for(int t:{43,67,135,191,192,193,257,385,426,1024,2048})trial(w,t,skew,ns,seed,s,false);
    std::fprintf(stderr,"PASS Q3K GateUp, scales, guards, generated unit projection, independent CPU pack.\n");
    CU(cudaStreamDestroy(s));return 0;
}
}
