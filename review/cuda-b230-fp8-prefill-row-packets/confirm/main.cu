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
void trial(int mode,int k,int rows,int pad,int ns,int seed,cudaStream_t s,bool poison){
    const int ldx=k+pad;
    const int padded=mode==2?((rows+255)/256*256):rows;
    const int width=mode==2?64:mode==1?k:128, groups=k/width;
    const int N=k*padded,M=groups*padded;
    const int shift=mode==2?0:(pad==4?4:0);
    std::mt19937 rng(seed+k+rows+mode);
    auto h=input(rows*ldx+shift,ldx,rng,poison);
    Buf<BF> x(h.size());x.fill(h);
    Buf<uint8_t> codes(N+2*G);Buf<float> scales(M+2*G);Buf<int> sums(mode==2?M+2*G:2*G);
    auto go=[&](char c){
        const bool stock=c=='A'||c=='R';
        auto* a=x.p+shift;auto* b=codes.p+G;auto* f=scales.p+G;
        if(mode==0){
            if(stock)fp8_block_quantize_kernel<<<(M+7)/8,256,0,s>>>(a,ldx,k,rows,b,f);
            else fp8_flat_kernel<<<(M+7)/8,256,0,s>>>(a,ldx,k,rows,b,f);
        }else if(mode==1){
            if(stock)fp8_row_quantize_kernel<<<rows,256,0,s>>>(a,ldx,k,b,f);
            else if(k>16384)fp8_row_quantize_kernel<<<rows,256,0,s>>>(a,ldx,k,b,f);
            else if(c=='D'){
                if(k<=2048)fp8_band_kernel<2,256><<<rows,256,0,s>>>(a,ldx,k,b,f);
                else if(k<=4096)fp8_band_kernel<4,256><<<rows,256,0,s>>>(a,ldx,k,b,f);
                else if(k<=8192)fp8_band_kernel<4,512><<<rows,512,0,s>>>(a,ldx,k,b,f);
                else fp8_band_kernel<8,512><<<rows,512,0,s>>>(a,ldx,k,b,f);
            }
            else {
                if(k<=4096)fp8_band_kernel<4,256><<<rows,256,0,s>>>(a,ldx,k,b,f);
                else if(k<=8192)fp8_band_kernel<8,256><<<rows,256,0,s>>>(a,ldx,k,b,f);
                else fp8_band_kernel<16,256><<<rows,256,0,s>>>(a,ldx,k,b,f);
            }
        }else{
            auto* d=reinterpret_cast<int8_t*>(b);
            if(stock)i8_quantize_kernel<<<M/256,256,0,s>>>(a,ldx,k,rows,padded,d,f,sums.p+G);
            else i8_striped_kernel<<<M/32,256,0,s>>>(a,ldx,k,rows,padded,d,f,sums.p+G);
        }
        CU(cudaGetLastError());
    };
    const auto tag=std::string(mode==2?"i8":mode==1?"fp8row":"fp8block")+(pad?"Pitch":"")+","+std::to_string(k)+","+std::to_string(rows)+","+std::to_string(seed);
    const std::string names=mode==1?"ARD":mode==0?"ARD":"ARB";
    std::vector<uint8_t> y;std::vector<float> z;std::vector<int> w;
    for(char c:names){
        const unsigned mark=c=='A'?0xa5:0x5a;
        codes.paint(mark,s);scales.paint(mark,s);sums.paint(mark,s);go(c);
        auto b=codes.get();auto f=scales.get();auto u=sums.get(); guard(b,mark);guard(f,mark);guard(u,mark);
        if(c=='A'){y=b;z=f;w=u;}
        else {
            if(std::memcmp(y.data()+G,b.data()+G,N)||std::memcmp(z.data()+G,f.data()+G,M*4)||(mode==2&&std::memcmp(w.data()+G,u.data()+G,M*4))) throw std::runtime_error("device mismatch "+tag+" "+c);
        }
    }
    if(!poison) for(int r=0;r<padded;++r){
        if(r>=8&&r<rows-1&&r%113)continue;
        for(int p=0;p<groups;++p){
            auto at=[&](int i){return r>=rows?0.f:__bfloat162float(h[shift+r*ldx+p*width+i]);};
            int si=G+(mode==2?p*padded+r:r*groups+p);
            float m=0.f;for(int j=0;j<width;++j)m=std::max(m,std::abs(at(j)));
            float sc=m/(mode==2?127.f:448.f),inv=sc==0.f?0.f:(mode==2?127.f/m:1.f/sc);
            need(sc==z[si],"oracle scale");
            int sum=0;
            for(int j=0;j<width;++j){
                int pos=j;
                float v=at(j)*inv;
                unsigned code;
                if(mode==2){
                    pos=(j/8%2)*32+(j%2)*16+(j/16)*4+(j/2%4);
                    const int value=std::clamp(int(std::nearbyint(v)),-127,127);
                    code=unsigned(value)&255;sum+=value;
                }else code=mx_code(v);
                if(y[G+r*k+p*width+pos]!=code)throw std::runtime_error("oracle code "+tag);
            }
            if(mode==2)need(sum==w[si],"oracle sum");
        }
    }
    if(ns) race(names,ns,std::clamp(33554432/N,2,64),rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(int mode=1;mode<=1;++mode){
        if(mode==1&&NINFERNO_BUILD_ARCH<120)continue;
        if(mode==0&&NINFERNO_BUILD_ARCH<89)continue;
        for(int pad:{0,mode==2?8:4})for(int k:{128,1408,6528,17408})
            for(bool p:{false,true})trial(mode,k,37,pad,0,seed,s,p);
        for(int k:{128,768,1920,2048,2176,3200,3968,4096,4224,4736,5120,6144,6656,8064,8192,8320,9472,12288,15360,16256,16384,16512,17408})
            for(int r:{17,64,129,256,512,1024,2048})
                trial(mode,k,r,0,ns,seed,s,false);
        for(int k:{1280,2176,4224,8192,8320,16384}) for(int r:{32,128,384})trial(mode,k,r,mode==2?8:4,ns,seed,s,false);
    }
    CU(cudaStreamDestroy(s));
    std::fprintf(stderr,"PASS stock byte checks, padded rows, poison, guards, CPU sampled tokens.\n");return 0;
}
}
