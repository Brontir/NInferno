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
namespace ninferno::ops::detail::gemma4::probe {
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
        return ninferno::ops::detail::gemma4::probe::run(std::stoi(argv[1]),std::stoi(argv[2]));
    }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}

namespace ninferno::ops::detail::gemma4::probe {
__global__ void halfway(float* out,const float2* cases,int n){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    const auto z=cases[i];
    const auto high=__frcp_rd(z.y);
    const auto low=__fmul_rn(high,__fmaf_rn(-z.y,high,1.f));
    out[i]=split_quotient(z.x,high,low);
}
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
void check_ties(cudaStream_t s){
    std::vector<float2> cases;
    for(int c=1;c<=126;++c)for(int j=0;j<7;++j)for(float sign:{-1.f,1.f}){
        float scaled=(e2[j]+e2[j+1])*.5f*e4(c);
        cases.push_back(make_float2(sign*scaled,e4(c)));
        float lo=scaled,hi=scaled;
        for(int p=0;p<8;++p){
            lo=std::nextafter(lo,0.f);hi=std::nextafter(hi,100000.f);
            cases.push_back(make_float2(sign*lo,e4(c)));cases.push_back(make_float2(sign*hi,e4(c)));
        }
        cases.push_back(make_float2(sign*0.f,e4(c)));
    }
    Buf<float> dst(cases.size());Buf<float2> z(cases.size());z.fill(cases);
    halfway<<<(cases.size()+127)/128,128,0,s>>>(dst.p,z.p,cases.size());
    CU(cudaGetLastError());
    auto q=dst.get();for(int i=0;i<cases.size();++i){
        float target=cases[i].x/cases[i].y;
        need(!std::memcmp(&q[i],&target,4),"midpoint");
    }
}
void trial(int t,int kind,int ns,int seed,cudaStream_t s,bool poison){
    const int M=t*kTopK,N=t*kHidden,groups=kHidden/16,tasks=M*groups;
    std::mt19937 rng(seed+t+kind);
    auto h=input(N,kHidden,rng,poison);
    std::vector<float> div(kExperts);
    for(auto& d:div)d=std::ldexp(float((rng()%253)+1),int(rng()%17)-11);
    if(poison&&t>128)for(int i=0;i<N;++i){
        std::uint16_t w=static_cast<std::uint16_t>(i);
        std::memcpy(&h[i],&w,2);
    }
    if(poison){div[1]=0.f;div[2]=1e38f;div[3]=0x1p-120f;}
    std::vector<int> experts(M),tokens(M);
    std::vector<std::pair<int,int>> pairs;
    for(int r=0;r<t;++r){
        int offset=kind==1?0:kind==2?(rng()%12):(rng()%kExperts);
        for(int j=0;j<kTopK;++j)pairs.emplace_back((offset+j*3)%kExperts,r);
    }
    std::sort(pairs.begin(),pairs.end());
    for(int i=0;i<M;++i){experts[i]=pairs[i].first;tokens[i]=pairs[i].second;}
    Buf<int> ids(M),rows(M);
    Buf<BF> x(h.size());
    Buf<float> d(kExperts);
    Buf<uint8_t> codes(tasks*8+2*G),scales(tasks+2*G);
    x.fill(h);ids.fill(experts);rows.fill(tokens);d.fill(div);
    auto go=[&](char c){
        const int threads=c=='D'||c=='S'?128:c=='F'||c=='H'?176:c=='I'?96:256;
        const auto f=c=='A'||c=='R'?quantize_per_expert_kernel:c=='W'||c=='S'?stock_dense:c=='F'?row_kernel:c=='H'?dense_row:proposed_expert;
        f<<<(tasks+threads-1)/threads,threads,0,s>>>(x.p,rows.p,ids.p,d.p,M,codes.p+G,scales.p+G);
        CU(cudaGetLastError());
    };
    const std::string names="ARWSDFHI";
    std::vector<uint8_t> ref,scale;
    for(char c:names){
        const int mark=c=='A'?0xa5:0x5a;
        codes.paint(mark,s);scales.paint(mark,s);
        go(c);
        auto data=codes.get();auto a=scales.get();guard(data,mark);guard(a,mark);
        if(c=='A'){
            ref=data;scale=a;
            if(!poison)for(int slot=0;slot<M;slot+=std::max(1,M/11))for(int g=0;g<groups;g+=3){
                int first=tokens[slot]*kHidden+16*g;
                int index=slot*groups+g;
                float peak=0;
                for(int j=0;j<16;++j)peak=std::max(peak,std::abs(__bfloat162float(h[first+j])));
                float divisor=div[experts[slot]];
                int sc=nearest(peak*divisor/6.f,127,e4);
                need(scale[index+G]==sc,"CPU scale");
                for(int j=0;j<16;++j){
                    float v=sc?__bfloat162float(h[first+j])*divisor/e4(sc):0.f;
                    int code=nearest(std::abs(v),8,[](int i){return e2[i];})+8*std::signbit(v);
                    need(((data[G+8*index+j/2]>>((j%2)*4))&15)==code,"CPU code");
                }
            }
        }else{
            need(!std::memcmp(ref.data()+G,data.data()+G,tasks*8),"all codes");
            need(!std::memcmp(scale.data()+G,a.data()+G,tasks),"all scales");
        }
    }
    if(!ns)return;
    std::string tag="kind"+std::to_string(kind)+","+std::to_string(kHidden)+","+std::to_string(t)+","+std::to_string(seed);
    race(names,ns,std::clamp(12582912/tasks,3,64),rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    check_ties(s);
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(int kind:{0,1,2}){
        for(int t:{1,9,83,129})trial(t,kind,0,seed,s,true);
        for(int t:{17,22,32,63,97,128,255,512,1024,1536,1789,2048,2304,2560,2880,3072,3200,3456,3679,3840,3999,4095,4096})trial(t,kind,ns,seed,s,false);
    }
    std::fprintf(stderr,"PASS all 126 scales, signed midpoint neighborhoods, complete stock codes, scales, guard, poison, CPU samples.\n");
    CU(cudaStreamDestroy(s));return 0;
}
}
