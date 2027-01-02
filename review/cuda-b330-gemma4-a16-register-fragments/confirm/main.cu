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
__host__ __device__ unsigned noise(unsigned v){
    v ^= v>>16;
    v *= 0x7feb352du;
    v ^= v>>15;
    v *= 0x846ca68bu;
    return v ^ (v>>16);
}
__global__ void init(unsigned* codes,uint8_t* scales,std::size_t n,unsigned seed){
    const int tid=threadIdx.x+blockIdx.x*blockDim.x;
    for(int i=tid;i<n/8;i+=gridDim.x*blockDim.x)codes[i]=noise(i+seed);
    for(int i=tid;i<n/16;i+=gridDim.x*blockDim.x)scales[i]=(4+(noise(i+seed)%3))<<3;
}
template<A16Mode M>
void trial(int T,int pool,bool oracle,int ns,int seed,cudaStream_t s,Buf<uint8_t>& codes,Buf<uint8_t>& scales){
    constexpr bool gate=M==A16Mode::GateUp;
    constexpr int W=gate?kInter:kHidden,K=gate?kHidden:kInter;
    const int n=T*8,A=gate?T:n;
    std::mt19937 rng(seed+T+pool);
    std::vector<std::vector<int>> picks(128);
    std::vector<int> shuffle(128);
    std::iota(shuffle.begin(),shuffle.end(),0);
    std::shuffle(shuffle.begin(),shuffle.end(),rng);
    for(int t=0;t<T;t++){
        std::shuffle(shuffle.begin(),shuffle.begin()+pool,rng);
        for(int i=0;i<8;i++)picks[shuffle[i]].push_back(t);
    }
    std::vector<int> pt,off,exp,col;
    std::vector<float> div;
    for(int e=0;e<128;e++){
        off.push_back(pt.size());div.push_back(float(1<<(e%4)));
        for(int c=0;c<picks[e].size();c+=64){exp.push_back(e);col.push_back(c);}
        pt.insert(pt.end(),picks[e].begin(),picks[e].end());
    }
    off.push_back(n);
    Buf<int> tokens(n),offsets(129),experts(exp.size()),columns(col.size()),cnt(1);
    Buf<float> divisors(128);
    divisors.fill(div);tokens.fill(pt);offsets.fill(off);experts.fill(exp);columns.fill(col);cnt.fill(std::vector<int>{int(exp.size())});
    auto h=input(A*K,K,rng,false);
    if(oracle)for(int r=0;r<A;r++)for(int p=0;p<K;p++)h[r*K+p]=__float2bfloat16_rn(p==(r*73+seed)%K?.25f:0.f);
    Buf<BF> xx(h.size()),out(n*W+2*G);xx.fill(h);
    auto go=[&](char c){
        const dim3 grid(A16Traits<M>::kRowBlocks,max_route_jobs(n));
        Jobs jobs{experts.p,columns.p,cnt.p};
        auto launch=[&]<int C>(){
            auto get=[&](auto kernel){
                kernel<<<grid,kA16Threads,0,s>>>(xx.p,tokens.p,offsets.p,jobs,codes.p,scales.p,divisors.p,out.p+G);
            };
            if(c=='D')get(a16_grouped_kernel<M,C>);
            else get(stock_projection<M,C>);
        };
        if(!gate&&T<=16)launch.template operator()<16>();
        else if(T<=32)launch.template operator()<32>();
        else launch.template operator()<64>();
        CU(cudaGetLastError());
    };
    const std::string names="ARD",tag=std::string(gate?"controlgate":(T>16?"activedown":"controldown"))+std::to_string(pool)+","+std::to_string(K)+","+std::to_string(T)+","+std::to_string(seed);
    std::vector<BF> stock;
    for(char c:names){
        const unsigned mark=c=='A'?0xa5:0x5a;
        out.paint(mark,s);go(c);
        auto v=out.get();guard(v,mark);
        if(c=='A'){stock=v;continue;}
        if(std::memcmp(v.data()+G,stock.data()+G,n*W*2))throw std::runtime_error("bytes "+tag+" arm "+c);
    }
    if(oracle)for(int e=0;e<128;e++)for(int t=off[e];t<off[e+1];t++){
        auto dot=[&](int row){
            int k=((gate?pt[t]:t)*73+seed)%K;
            int gr=e*(gate?2*W:W)+row;
            int z=gr*K+k;
            int nibble=(noise(z/8+seed)>>(4*(z%8)))&15;
            float vals[]={0,.5,1,1.5,2,3,4,6};
            int idx=512*(gr/128*(K/64)+k/64)+(gr%32)*16+4*((gr/32)%4)+(k/16)%4;
            float scale=std::ldexp(1.f,int(noise(idx+seed)%3)-3);
            return .25*vals[nibble&7]*(nibble&8?-1:1)*scale/div[e];
        };
        for(int i=0;i<W;i++){
            double a=dot(i);
            double y=gate?.5*a*(1+std::tanh(.7978845608028654*(a+.044715*a*a*a)))*dot(i+W):a;
            double actual=__bfloat162float(stock[G+t*W+i]);
            need(std::abs(y-actual)<.004*std::abs(y)+1e-7,"reference");
        }
    }
    if(ns) race(names,ns,2,rng,s,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    constexpr int n=128*2*704*2816;
    Buf<uint8_t> codes(n/2);Buf<uint8_t> scales(n/16);
    init<<<1024,256,0,s>>>(reinterpret_cast<unsigned*>(codes.p),scales.p,n,seed);
    CU(cudaGetLastError());
    auto runall=[&]<A16Mode M>(){
        for(int p:{8,128})for(int t:{1,16,19,33,65})trial<M>(t,p,true,0,seed,s,codes,scales);
        for(int p:{8,17,32,64,128})for(int t:{4,8,15,16,17,19,24,27,31,32,33,48,63,64,65,96,128,256,512,1024}) if constexpr(M==A16Mode::GateUp){if(p==8||p==128)if(t==16||t==17||t==32||t==33)trial<M>(t,p,false,ns,seed,s,codes,scales);}else
            trial<M>(t,p,false,ns,seed,s,codes,scales);
    };
    runall.template operator()<A16Mode::GateUp>();
    runall.template operator()<A16Mode::Down>();
    CU(cudaStreamDestroy(s));std::fprintf(stderr,"PASS stock BF16 bytes, dyadic CPU reference, guards.\n");
    return 0;
}
}
