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
float mx_value(unsigned c){return std::ldexp(float(c<8?c:8+(c&7)),std::max(1,int(c>>3))-10);}
constexpr float fp4[8]={0.0f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
struct Term{unsigned scale=0;uint64_t codes=0;};
Term ref_term(float (&values)[16],int choice){
    float m=0.f;
    for(float a:values)m=std::max(m,std::abs(a));
    Term r;
    r.scale=mx_code(m*(choice?.25f:1.f/6.f));
    if(r.scale==0)return r;
    float scale=mx_value(r.scale);
    float inv=1.f/scale;
    for(int j=0;j<16;++j){
        float v=values[j]*inv;
        unsigned best=0;
        float dist=std::abs(v);
        for(unsigned i=1;i<8;i++){
            float d=std::abs(std::abs(v)-fp4[i]);
            if(d<dist||(dist==d&&!(i&1))){best=i;dist=d;}
        }
        bool neg=std::signbit(v);
        r.codes |= uint64_t(best+8*neg)<<(4*j);
        values[j]=std::fma(neg?fp4[best]:-fp4[best],scale,values[j]);
    }
    return r;
}
template<int M>
void trial(int k,int rows,int ns,int seed,cudaStream_t s,bool poison){
    const int ld=((k+127)/128)*128;
    const int ldx=k+(poison?16:0);
    const int tasks=(ld/32)*rows;
    const auto count=std::size_t(ld)*rows;
    std::mt19937 rng(seed+k+rows+M);
    Buf<BF> x(size_t(ldx)*rows);
    Buf<std::int8_t> dst(count+2*G);
    Buf<float> scales(tasks+2*G),sums(tasks+2*G);
    auto h=input(x.n,ldx,rng,poison);
    x.fill(h);CU(cudaDeviceSynchronize());
    const MoeW4a8Buffers out{dst.p+G,scales.p+G,sums.p+G,ld};
    auto go=[&](char arm){
        auto* codes=reinterpret_cast<std::uint8_t*>(out.codes);
        auto* sc=reinterpret_cast<std::uint8_t*>(out.scales);
        const int threads=((ld/16+31)/32)*32;
        if constexpr(M==0){
            if(arm=='A'||arm=='R')moe_a4x2_quantize_kernel<<<rows,256,0,s>>>(x.p,ldx,k,ld,codes,sc,out.sums);
            else if(arm=='V')retained_a4x2<false><<<rows,threads,0,s>>>(x.p,ldx,k,ld,codes,sc,out.sums);
            else retained_a4x2<true><<<rows,2*threads,0,s>>>(x.p,ldx,k,ld,codes,sc,out.sums);
        }else if(arm=='A'||arm=='R'){
            if constexpr(M==1)launch_moe_mx8_quantize(x.p,ldx,k,rows,out,s);
            else moe_mx8_wide_quantize_kernel<<<(2*tasks+255)/256,256,0,s>>>(x.p,ldx,k,ld,rows,codes,sc);
        }else if(arm=='W')launch_short_pack<true>(x.p,ldx,k,tasks,out,s);
        else if(arm=='Q')packed_mx8<M==2,4><<<dim3((ld/32+31)/32,rows),128,0,s>>>(x.p,ldx,k,ld,out.codes,out.scales);
        else packed_mx8<M==2,8><<<dim3((ld/32+15)/16,rows),128,0,s>>>(x.p,ldx,k,ld,out.codes,out.scales);
        CU(cudaGetLastError());
    };
    const std::string names=M==0?"ARVP":(M==1?"ARWQE":"ARQE");
    std::vector<int8_t> reference;
    std::vector<float> refScale,refSum;
    for(char arm:names){
        const unsigned marker=arm=='A'?0xa5:0x5a;
        dst.paint(marker,s);scales.paint(marker,s);sums.paint(marker,s);
        go(arm);CU(cudaStreamSynchronize(s));
        auto y=dst.get();auto b=scales.get();auto u=sums.get();
        guard(y,marker);guard(b,marker);guard(u,marker);
        auto* bytes=reinterpret_cast<uint8_t*>(b.data()+G);
        if constexpr(M!=0){
            for(size_t i=0;i<u.size()*4;++i)need(reinterpret_cast<uint8_t*>(u.data())[i]==marker,"unused sum");
        }else{
            for(int j=0;j<tasks;++j)if(j%(ld/32))need(std::bit_cast<unsigned>(u[G+j])==marker*0x01010101U,"untouched factor");
        }
        if constexpr(M==2)for(int j=tasks;j<tasks*4;++j)need(bytes[j]==marker,"untouched scale");
        if(arm=='A'){
            reference=y;refScale=b;refSum=u;
            if(!poison)for(int row=0;row<rows;row+=std::max(1,rows/11)){
                auto value=[&](int i){return i<k?__bfloat162float(h[row*ldx+i]):0.f;};
                if constexpr(M==0){
                    float peak=0.f;
                    for(int i=0;i<k;++i)peak=std::max(peak,std::abs(value(i)));
                    const float factor=peak>0.f?std::ldexp(1.f,10-std::ilogb(peak)):1.f;
                    need(u[G+row*(ld/32)]==1.f/factor,"host factor");
                    for(int g=0;g<ld/16;++g){
                        float least=INFINITY;Term t[2]{};
                        for(int i=0;i<2;++i){
                            float left[16];
                            for(int p=0;p<16;++p)left[p]=factor*value(16*g+p);
                            auto first=ref_term(left,i);
                            for(int j=0;j<2;++j){
                                float rest[16];std::copy(left,left+16,rest);
                                auto second=ref_term(rest,j);
                                float error=0.f;
                                for(float x:rest)error=std::fma(x,x,error);
                                if(error<least){least=error;t[0]=first;t[1]=second;}
                            }
                        }
                        for(int i=0;i<2;++i){
                            uint64_t codes;std::memcpy(&codes,y.data()+G+row*ld+i*ld/2+8*g,8);
                            need(bytes[row*ld/8+(g/4)*8+i*4+(g%4)]==t[i].scale,"host term scale");
                            if(codes!=t[i].codes){
                                std::fprintf(stderr,"row=%d g=%d i=%d got=%llx want=%llx\n",row,g,i,(long long)codes,(long long)t[i].codes);
                                throw std::runtime_error("host term codes");
                            }
                        }
                    }
                } else for(int t=0;t<ld/32;++t){
                    float peak=0.f;
                    for(int j=0;j<32;++j)peak=std::max(peak,std::abs(value(t*32+j)));
                    int e=-126;
                    while(std::ldexp(448.f,e)<peak)++e;
                    if(M==2)need(bytes[row*ld/32+t]==(peak>0?e+127:0),"mx host exponent");
                    else need(b[G+row*ld/32+t]==(peak>0?std::ldexp(1.f,e):0.f),"mx host scale");
                    for(int j=0;j<32;++j){
                        unsigned c=peak>0?mx_code(std::ldexp(value(t*32+j),-e)):0;
                        int pos=M==1?j:4*(j/8)+16*((j/4)%2)+j%4;
                        need(uint8_t(y[G+row*ld+t*32+pos])==c,"mx host code");
                    }
                }
            }
        }
        need(!std::memcmp(y.data()+G,reference.data()+G,count),"codes");
        need(!std::memcmp(b.data()+G,refScale.data()+G,(M==2?1:4)*tasks),"scales");
        if constexpr(M==0)for(int t=0;t<rows;++t)
           need(!std::memcmp(u.data()+G+t*ld/32,refSum.data()+G+t*ld/32,4),"factor");
    }
    need(!std::memcmp(x.get().data(),h.data(),x.n*2),"input");
    if(poison)return;
    std::string tag=(M==0?"A4,":(M==1?"MX,":"XW,"))+std::to_string(k)+","+std::to_string(rows)+","+std::to_string(seed);
    race(names,ns,std::clamp(150000/tasks,1,6),rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(int k:{64,128,512,704,1152,2048,2304,2880,4096}){
        trial<0>(k,257,ns,seed,s,true);
        trial<1>(k,257,ns,seed,s,true);
        trial<2>(k,257,ns,seed,s,true);
    }
    for(int t:{43,64,127,256,512,1024,1408,1536,2048,4096}){
        if(t<1536){
            trial<1>(2880,t,ns,seed,s,false);trial<1>(2880,4*t,ns,seed,s,false);
        }else{
            trial<2>(2880,t,ns,seed,s,false);trial<2>(2880,4*t,ns,seed,s,false);
        }
    }
    for(int t:{43,64,135,256,512,1024,2048,4096}){
        trial<0>(2048,t,ns,seed,s,false);trial<0>(512,8*t,ns,seed,s,false);
        trial<0>(2304,t,ns,seed,s,false);trial<0>(1152,8*t,ns,seed,s,false);
        trial<0>(2816,t,ns,seed,s,false);trial<0>(704,8*t,ns,seed,s,false);
    }
    std::fprintf(stderr,"PASS stock and two retained arms, narrow and wide MX8. Guards, poison, CPU.\n");
    CU(cudaStreamDestroy(s));return 0;
}
}
