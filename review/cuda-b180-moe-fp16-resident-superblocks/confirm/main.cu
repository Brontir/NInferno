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
        std::fprintf(stderr,"%s sm%d%d sms %d L2 %d\n",p.name,p.major,p.minor,p.multiProcessorCount,p.l2CacheSize);
        if(p.major*10+p.minor!=NINFERNO_BUILD_ARCH)return 3;
        return ninferno::ops::detail::moe::probe::run(std::stoi(argv[1]),std::stoi(argv[2]));
    }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}

namespace ninferno::ops::detail::moe::probe {
// Host-side inverse of the operand permutation, independent of value_of.
int quartet(char order,int c,int step) {
    const int run=step/4, i=step%4;
    if(order=='N' || order=='I')return 64*c+4*step;
    if(order=='H')return 64*c+32*(i/2)+8*run+4*(i%2);
    if(order=='K')return 128*(c/2)+64*(run%2)+16*i+8*(c%2)+4*(run/2);
    if(order=='T')return 128*(c/2)+32*i+16*(c%2)+4*run;
    if(order=='X')return 64*c+16*i+4*run;
    if(order=='S')return 64*c+32*(run%2)+16*(i/2)+8*(run/2)+4*(i%2);
    throw std::runtime_error("order");
}
template<class C>
void trial(char order,int k,int tokens,bool alias,bool poison,int ns,int seed,cudaStream_t s){
    const int width=(k+255)/256*256;
    const int ldx=alias?width:k+(poison?16:0);
    std::mt19937 rng(seed+tokens+k);
    Buf<BF> saved(size_t(tokens)*ldx),work(saved.n+2*G);
    Buf<unsigned short> out(size_t(tokens)*width+2*G);
    Buf<float> scales(tokens+2*G);
    auto host=input(saved.n,ldx,rng,poison);
    saved.fill(host);CU(cudaDeviceSynchronize());
    auto reset=[&](){CU(cudaMemcpyAsync(work.p+G,saved.p,saved.n*2,cudaMemcpyDeviceToDevice,s));};
    const bool chosen=!alias && use_superblock_pack(width/256,tokens,device_class().l2_bytes);
    auto go=[&](char arm){
        auto* values=alias?reinterpret_cast<uint8_t*>(work.p+G):reinterpret_cast<uint8_t*>(out.p+G);
        if(arm=='A'||arm=='R'||!chosen){
            CU(pdl::launch({dim3((tokens+3)/4),dim3(128),static_cast<unsigned>(4*width*2),s},
                false,false,moe_wide_prepare<C>,static_cast<const BF*>(work.p+G),ldx,k,tokens,values,scales.p+G));
        }else{
            CU(pdl::launch({dim3(tokens),dim3(width/8),0,s},
                false,false,prepare_superblocks<C>,
                static_cast<const BF*>(work.p+G),ldx,k,values,scales.p+G));
        }
    };
    const std::string arms=chosen?"ARD":"ARF";
    std::vector<unsigned short> packed;std::vector<float> factors;
    for(char arm:arms){
        const unsigned marker=arm=='A'?0xa5:0x5a;
        work.paint(marker,s);out.paint(marker,s);scales.paint(marker,s);
        reset();go(arm);CU(cudaStreamSynchronize(s));
        auto y=out.get();auto v=work.get();auto q=scales.get();
        guard(y,marker);guard(v,marker);guard(q,marker);
        if(alias)std::memcpy(y.data()+G,v.data()+G,size_t(tokens)*width*2);
        else need(!std::memcmp(v.data()+G,host.data(),host.size()*2),"source");
        if(arm=='A'){
            packed=y;factors=q;
            if(!poison)for(int row=0;row<tokens;row+=std::max(1,tokens/13)){
                float most=0x1p-100f;
                for(int l=0;l<k;l++)most=std::max(most,std::abs(__bfloat162float(host[row*ldx+l])));
                const float f=std::ldexp(float(std::bit_ceil(unsigned(width))),std::ilogb(most)-6);
                need(q[row+G]==f,"oracle scale");
                for(int i=0;i<width;i++){
                    int col=(i/8)%4,step=(i/32)%8*2+(i/4)%2;
                    int at=(i/256)*256+quartet(order,col,step)+i%4;
                    float a=at<k?__bfloat162float(host[row*ldx+at])/f:0.f;
                    auto b=__float2half_rn(a);
                    uint16_t u;std::memcpy(&u,&b,2);
                    if(u!=y[G+row*width+i]){
                        std::fprintf(stderr,"order=%c k=%d row=%d i=%d at=%d got=%d want=%d\n",order,k,row,i,at,int(y[G+row*width+i]),int(u));
                        throw std::runtime_error("oracle");
                    }
                }
            }
        }
        need(!std::memcmp(y.data()+G,packed.data()+G,size_t(tokens)*width*2),"output");
        need(!std::memcmp(q.data()+G,factors.data()+G,4*tokens),"scales");
    }
    if(poison)return;
    std::string tag=std::string(1,order)+","+std::to_string(k)+","+std::to_string(tokens)+","+std::to_string(int(alias))+","+std::to_string(seed);
    race(arms,ns,alias?1:8,rng,s,tag,go,reset);
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    std::puts("order,k,tokens,alias,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    const auto test=[&]<class C>(char order){
        for(int k:{256,512,1024,1280,2048,2816,4096})for(bool alias:{false,true})
            trial<C>(order,k,257,alias,true,ns,seed,s);
        for(int t:{43,67,95,135,193,255,385,426,800,1024,2048,4096}){
            trial<C>(order,2048,t,true,false,ns,seed,s);
            for(int k:{512,1024})trial<C>(order,k,8*t,true,false,ns,seed,s);
            for(int k:{2048,2304,2816,4096})trial<C>(order,k,t,false,false,ns,seed,s);
        }
        for(int k:{2048,2304,2816,4096}){
            const int limit=int(device_class().l2_bytes/(6*k+4));
            for(int t:{limit-8,limit-1,limit,limit+1,limit+8}){
                if(t<1||t>4096)continue;
                const int old[]={43,67,95,135,193,255,385,426,800,1024,2048,4096};
                if(std::find(std::begin(old),std::end(old),t)==std::end(old))
                    trial<C>(order,k,t,false,false,ns,seed,s);
            }
        }
    };
#if NINFERNO_BUILD_ARCH < 90
    test.template operator()<wide::Q45K<5>>('H');
    test.template operator()<Q4KFrag>('K');
    for(int k:{64,128,192,320,704,1152,1984,2112,2624})for(bool alias:{false,true}){
        trial<wide::Nvfp4<true>>('N',k,1031,alias,true,ns,seed,s);
        if(k<704 || k>1152)continue;
        for(int t:{43,67,95,135,193,255,385,426,800,1024,2048,4096})trial<wide::Nvfp4<true>>('N',k,(alias?8:1)*t,alias,false,ns,seed,s);
    }
#endif
    test.template operator()<wide::Q3K>('T');
    test.template operator()<Iq3XxsFrag>('X');
    test.template operator()<Iq2SFrag>('S');
    test.template operator()<wide::Iq3S>('I');
    std::fprintf(stderr,"PASS stock and proposed production preparation. Aliasing, source, guards, tails, poison, finite CPU oracle.\n");
    CU(cudaStreamDestroy(s));return 0;
}
}
