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
        std::fprintf(stderr,"%s sm%d%d sms %d\n",p.name,p.major,p.minor,p.multiProcessorCount);
        if(p.major*10+p.minor!=NINFERNO_BUILD_ARCH)return 3;
        return ninferno::ops::detail::moe::probe::run(std::stoi(argv[1]),std::stoi(argv[2]));
    }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}

namespace ninferno::ops::detail::moe::probe {
unsigned mx_code(float x){
    // Decode the finite E4M3 levels to powers of two. At a midpoint take the even code.
    static const auto values=[](){
        std::vector<float> r;
        for(int c=0;c<=126;++c) r.push_back(std::ldexp(float(c<8?c:8+(c&7)),std::max(1,c>>3)-10));
        return r;
    }();
    const float a=std::fabs(x);
    int h=std::min(126,int(std::lower_bound(values.begin(),values.end(),a)-values.begin()));
    if(h>0&&(a-values[h-1]<values[h]-a || ((h&1)&&a-values[h-1]==values[h]-a))) --h;
    return h+(std::signbit(x)?128U:0U);
}
template<bool M>
void trial(int k,int rows,int ns,int seed,cudaStream_t s,bool poison){
    const int tasks=(k/32)*rows;
    const auto count=std::size_t(k)*rows;
    std::mt19937 rng(seed+k+rows+M);
    Buf<BF> x(count);
    Buf<std::int8_t> dst(count+2*G);
    Buf<float> scales(tasks+2*G),sums(tasks+2*G);
    auto h=input(count,k,rng,poison);
    x.fill(h);CU(cudaDeviceSynchronize());
    const MoeW4a8Buffers out{dst.p+G,scales.p+G,sums.p+G,k};
    auto go=[&](char arm){
        if(arm=='A'||arm=='R'){
            if constexpr(M) launch_moe_mx8_quantize(x.p,k,k,rows,out,s);
            else launch_moe_w4a8_quantize(x.p,k,k,rows,out,s);
        }else if(arm=='W')launch_short_pack<M>(x.p,k,k,tasks,out,s);
        else if(arm=='S'){
           if constexpr(M)moe_mx8_quantize_kernel<true><<<(tasks+127)/128,128,0,s>>>(x.p,k,k,k,rows,out.codes,out.scales);
           else moe_w4a8_quantize_kernel<true><<<(tasks+127)/128,128,0,s>>>(x.p,k,k,k,rows,out.codes,out.scales,out.sums);
        }else if(arm=='U')word_pack<1,true><<<(tasks+127)/128,128,0,s>>>(x.p,tasks,out.codes,out.scales,out.sums);
        else if(arm=='D')word_pack<2,true><<<(tasks+63)/64,128,0,s>>>(x.p,tasks,out.codes,out.scales,out.sums);
        else if(arm=='Q')word_pack<4,true><<<(tasks+31)/32,128,0,s>>>(x.p,tasks,out.codes,out.scales,out.sums);
        else if(arm=='I')word_pack<2,false><<<(tasks+63)/64,128,0,s>>>(x.p,tasks,out.codes,out.scales,out.sums);
                else throw std::runtime_error("arm");
        CU(cudaGetLastError());
    };
    const std::string names="ARWSUDQI";
    std::vector<int8_t> reference;
    std::vector<float> refScale,refSum;
    for(char arm:names){
        const unsigned marker=arm=='A'?0xa5:0x5a;
        dst.paint(marker,s);scales.paint(marker,s);sums.paint(marker,s);
        go(arm);CU(cudaStreamSynchronize(s));
        auto y=dst.get();auto b=scales.get();auto u=sums.get();
        guard(y,marker);guard(b,marker);guard(u,marker);
        if constexpr(M)for(size_t i=0;i<u.size()*4;++i)need(reinterpret_cast<uint8_t*>(u.data())[i]==marker,"unused sum");
        if(arm=='A'){
            reference=y;refScale=b;refSum=u;
            if(!poison)for(int t=0;t<tasks;t+=std::max(1,tasks/67)){
                float peak=0.f;
                for(int j=0;j<32;++j)peak=std::max(peak,std::abs(__bfloat162float(h[t*32+j])));
                float scale=peak/127.f,inv=peak>0?127.f/peak:0.f;
                if constexpr(M){
                    if(peak>0.f){
                        int e=-126;
                        while(std::ldexp(448.f,e)<peak)++e;
                        scale=std::ldexp(1.f,e);inv=std::ldexp(1.f,-e);
                    }
                }
                need(b[t+G]==scale,"host scale");
                int sum=0;
                for(int j=0;j<32;++j){
                    float f=__bfloat162float(h[t*32+j])*inv;
                    int code=std::clamp(int(std::nearbyint(f)),-127,127);
                    if constexpr(M)code=peak>0.f?int(mx_code(f)):0;
                    need(uint8_t(y[G+t*32+j])==uint8_t(code),"host code");
                    sum+=code;
                }
                if constexpr(!M)need(u[t+G]==scale*sum,"host sum");
            }
        }
        if(std::memcmp(y.data()+G,reference.data()+G,count)!=0){
           for(size_t i=0;i<count;++i)if(y[i+G]!=reference[i+G]){
              std::fprintf(stderr,"m=%d arm=%c poison=%d k=%d rows=%d at=%lld got=%d ref=%d\n",int(M),arm,poison,k,rows,(long long)i,int(y[i+G]),int(reference[i+G]));break;
           }
           throw std::runtime_error("codes");
        }
        need(!std::memcmp(b.data()+G,refScale.data()+G,4*tasks),"scales");
        if constexpr(!M) need(!std::memcmp(u.data()+G,refSum.data()+G,4*tasks),"sums");
    }
    need(!std::memcmp(x.get().data(),h.data(),count*2),"input");
    if(poison||short_pack(tasks,device_class().sms))return;
    std::string tag=(M?"MX,":"INT,")+std::to_string(k)+","+std::to_string(rows)+","+std::to_string(seed);
    race(names,ns,std::clamp(250000/tasks,1,8),rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(int k:{128,512,2048,2816}){
        trial<false>(k,521,ns,seed,s,true);
        trial<false>(k,1,ns,seed,s,true);
    }
    for(int t:{43,79,128,257,512,1024,2048,4096}){
        trial<false>(2048,t,ns,seed,s,false);
        trial<false>(512,t*8,ns,seed,s,false);
        trial<false>(2816,t,ns,seed,s,false);
        trial<false>(1152,t*8,ns,seed,s,false);
        trial<false>(2304,t,ns,seed,s,false);
    }

    std::fprintf(stderr,"PASS stock, repeated stock, short warp, single thread and word pack variants. Guards and finite CPU oracle passed.\n");
    CU(cudaStreamDestroy(s));return 0;
}
}
