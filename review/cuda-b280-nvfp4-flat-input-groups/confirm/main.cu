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
namespace ninferno::ops::detail::generic::probe {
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
        return ninferno::ops::detail::generic::probe::run(std::stoi(argv[1]),std::stoi(argv[2]));
    }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}

namespace ninferno::ops::detail::generic::probe {
float e4(int c){
    return std::ldexp(float(c<8?c:8+(c&7)),std::max(1,c>>3)-10);
}
constexpr float e2[]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
int nearest(float value,int n,auto decode){
    int best=0;
    for(int c=1;c<n;++c){
        float a=std::abs(value-decode(c)),b=std::abs(value-decode(best));
        if(a<b||(a==b&&!(c&1)))best=c;
    }
    return best;
}
void trial(int k,int t,int ns,int seed,cudaStream_t s,int mode,bool poison=false){
    std::mt19937 rng(seed+k+t);
    const auto layout=mode==2?Nvfp4ScaleLayout::Tiled128:mode==3?Nvfp4ScaleLayout::Tiled256:Nvfp4ScaleLayout::RowMajor;
    const bool tiled=mode==2||mode==3;
    const int pitch=mode==1?k+16:k;
    const int n=k*t,tasks=n/16,groups=tiled?(k+255)/256*16:k/16;
    const int rows=nvfp4_a4_padded_tokens(t,layout),len=groups*rows;
    const float d=std::ldexp(float((rng()%127)+1),int(rng()%13)-8);
    auto h=input(t*pitch,pitch,rng,poison);
    const int copies=mode==4?int((128LL*1024*1024-1)/(n*2+n/2+len)+1):1;
    Buf<BF> x(h.size()*copies);x.fill(h);
    for(int i=1;i<copies;++i)CU(cudaMemcpyAsync(x.p+i*h.size(),x.p,h.size()*2,cudaMemcpyDeviceToDevice,s));
    Buf<uint8_t> codes(tasks*8*copies+2*G),scales(len*copies+2*G);
    int turn=0;
    auto go=[&](char c){
        const int slot=turn++%copies;
        Nvfp4A4Workspace ws{codes.p+G+slot*tasks*8,scales.p+G+slot*len,std::size_t(len)};
        const auto* src=x.p+slot*h.size();
        if(c=='D')launch_nvfp4_a4_quantize(src,pitch,k,t,d,ws,layout,s);
        else stock::launch_nvfp4_a4_quantize(src,pitch,k,t,d,ws,layout,s);
        CU(cudaGetLastError());
    };
    const std::string names="ARD";
    std::vector<uint8_t> ref,scale;
    for(char c:names){
        const int mark=c=='A'?0xa5:0x5a;
        codes.paint(mark,s);scales.paint(mark,s);turn=0;go(c);
        auto data=codes.get();auto a=scales.get();guard(data,mark);guard(a,mark);
        if(c=='A'){
            ref=data;scale=a;
            int tile=mode==2?128:256;
            auto at=[&](int row,int g){
                if(!tiled)return row*groups+g;
                return (row/tile*groups+(g/16)*16)*tile+(row%tile)*16+(g%16);
            };
            if(tiled)for(int r=0;r<rows;++r)for(int g=r<t?k/16:0;g<groups;++g)need(a[G+at(r,g)]==0,"padded scale");
            if(!poison)for(int slot=0;slot<t;slot+=std::max(1,t/11))for(int g=0;g<k/16;g+=3){
                int first=slot*pitch+16*g;
                int index=slot*(k/16)+g;
                float peak=0;
                for(int j=0;j<16;++j)peak=std::max(peak,std::abs(__bfloat162float(h[first+j])));
                int sc=nearest(peak*d/6.f,127,e4);
                need(scale[at(slot,g)+G]==sc,"CPU scale");
                for(int j=0;j<16;++j){
                    float v=sc?__bfloat162float(h[first+j])*d/e4(sc):0.f;
                    int code=nearest(std::abs(v),8,[](int i){return e2[i];})+8*std::signbit(v);
                    need(((data[G+8*index+j/2]>>((j%2)*4))&15)==code,"CPU code");
                }
            }
        }else{
            need(!std::memcmp(ref.data()+G,data.data()+G,tasks*8),"all codes");
            need(!std::memcmp(scale.data()+G,a.data()+G,len),"all scales");
        }
    }
    if(!ns)return;
    std::string tag=std::string(mode==0?"activeHot":mode==4?"activeDRAM":mode==1?"controlPitch":mode==2?"controlT128":"controlT256")+","+std::to_string(k)+","+std::to_string(t)+","+std::to_string(seed);
    race(names,ns,mode==4?copies:std::clamp(12582912/tasks,3,64),rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(int k:{64,128,448,512,1024,1536,1984,2048,2112,2560,2816,3072,4096,5120,6144,6656,7168,8192,12288,16384,19968}){
        for(int mode=0;mode<4;++mode)trial(k,39,0,seed,s,mode,true);
        for(int t:{1,3,7,9,16,19,25,32,49,64,96,129,191,255,257,384,512,768,1024,1536,2048})trial(k,t,ns,seed,s,0);
        if(k==2112||k==5120)for(int mode=1;mode<=3;++mode)for(int t:{1,64,127,128,129,255,256,257,511,1024})trial(k,t,ns,seed,s,mode);
        if(k==2112||k==5120||k==8192)for(int t:{127,384,1024,2048})trial(k,t,ns,seed,s,4);
    }
    std::fprintf(stderr,"PASS scales, stride, TMA padding, all stock codes, guard, poison, CPU samples.\n");
    CU(cudaStreamDestroy(s));return 0;
}
}
