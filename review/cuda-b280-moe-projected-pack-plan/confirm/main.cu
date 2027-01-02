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
namespace ninferno::ops::detail::moe::probe {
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
        CU(cudaStreamEndCapture(s,&graph));size_t n=0;CU(cudaGraphGetNodes(graph,nullptr,&n));need(n==size_t(batch)*(k=='D'?1:2),"graph");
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
void trial(int E,int K,int k,int t,int group,int shape,bool pdl,int ns,int seed,cudaStream_t stream){
    const int ld=((k+255)/256)*256,blocks=ld/32;
    const int lanes=blocks/group<=24?8:blocks/group<=48?16:32;
    const int a=K*t,b=t*blocks,N=a*6+1+37;
    std::mt19937 rng(seed+k+t+shape);
    std::vector<BF> h=input(k*t,k,rng,false),scores(E*t);
    std::vector<float> bias(E),scale(E);
    for(int e=0;e<E;++e){bias[e]=float(int(rng()%5)-2)/32.f;scale[e]=float(1+rng()%25)/16.f;}
    for(int i=0;i<t*E;++i)scores[i]=__float2bfloat16_rn(shape==1?0.f:shape==2?float((i%E)%11):float(int(rng()%65)-32)/16.f);
    Buf<BF> x(h.size()),logits(scores.size());x.fill(h);logits.fill(scores);
    Buf<float> add(E),mul(E);add.fill(bias);mul.fill(scale);
    Buf<float> f(E*t),weights(a+2*G),scales(b+2*G),sums(b+2*G);
    Buf<std::int8_t> codes(b*32+2*G);
    Buf<int> state(N+2*G);auto* first=state.p+G;
    GemmArgs q{};
    q.x=logits.p;q.rows=E;q.tokens=t;q.out_f32=f.p;q.pdl=pdl;
    q.xq=x.p;q.xq_ldx=k;q.xq_k=k;q.xq_ld=ld;q.xq_lanes=lanes;q.xq_group=group;
    q.xq_codes=codes.p+G;q.xq_scales=scales.p+G;q.xq_sums=sums.p+G;
    SelectArgs s{};
    s.logits=f.p;s.selection_bias=shape==1?nullptr:add.p;s.expert_scale=shape==2?nullptr:mul.p;
    s.experts=E;s.top_k=K;s.tokens=t;s.sigmoid=1;s.renormalize=shape!=2;s.routed_scale=1.5f;
    s.ids=first;s.weights=weights.p+G;
    PlanArgs plan{};
    plan.ids=first;plan.assignments=a;plan.top_k=K;plan.experts=E;plan.job_columns=8;
    plan.packed_token=first+a;plan.slot_of=first+2*a;plan.job_expert=first+3*a;
    plan.job_begin=first+4*a;plan.job_count=first+5*a;plan.job_total=first+6*a;
    plan.zero_tickets=first+6*a+1;plan.zero_count=37;
    auto go=[&](char c){
        if(c=='D')need(try_packed_plan(s,plan,q,stream,pdl),"dispatch");
        else{old_projected(q,stream);old_plan(s,plan,stream);}
    };
    const std::string tag="e"+std::to_string(E)+"_k"+std::to_string(K)+"_g"+std::to_string(group)+"_d"+std::to_string(shape)+"_p"+std::to_string(pdl)+","+std::to_string(k)+","+std::to_string(t)+","+std::to_string(seed);
    const std::string names="ARD";
    std::vector<int> ints;
    std::vector<float> ws,sc,su;
    std::vector<int8_t> qs;
    for(char c:names){
        const unsigned mark=c=='A'?0xa5:0x5a;
        state.paint(0xa5,stream);weights.paint(mark,stream);
        scales.paint(mark,stream);sums.paint(mark,stream);codes.paint(mark,stream);f.paint(mark,stream);
        go(c);auto i=state.get();auto w=weights.get(),z=scales.get(),ss=sums.get();auto code=codes.get();
        guard(i,0xa5);guard(w,mark);guard(z,mark);guard(ss,mark);guard(code,mark);
        if(c=='A'){ints=i;ws=w;sc=z;su=ss;qs=code;continue;}
        if(i!=ints||std::memcmp(w.data()+G,ws.data()+G,a*4)||std::memcmp(z.data()+G,sc.data()+G,b*4)||std::memcmp(ss.data()+G,su.data()+G,b*4)||std::memcmp(code.data()+G,qs.data()+G,b*32))throw std::runtime_error("device mismatch "+tag+" "+c);
    }
    std::vector<int> ids;
    for(int r=0;r<t;++r){
        std::vector<float> prob(E);std::vector<int> order(E);
        std::iota(order.begin(),order.end(),0);
        for(int e=0;e<E;++e)prob[e]=1.f/(1.f+std::exp(-__bfloat162float(scores[r*E+e])));
        auto ranking=[&](int e){return prob[e]+(s.selection_bias?bias[e]:0.f);};
        std::stable_sort(order.begin(),order.end(),[&](int x,int y){return ranking(x)>ranking(y);});
        float total=0;for(int j=0;j<K;++j)total+=prob[order[j]];
        for(int j=0;j<K;++j){
            int id=order[j];ids.push_back(id);
            if(ints[G+K*r+j]!=id)throw std::runtime_error("selection "+tag);
            float w=prob[id]/(s.renormalize?total:1.f)*s.routed_scale*(s.expert_scale?scale[id]:1.f);
            need(std::abs(w-ws[G+K*r+j])<2e-6f,"oracle weight");
        }
        int slot=0;
        for(int src=0;src<blocks;src+=group*lanes){
            for(int j=0;j<group;++j)for(int lane=0;lane<lanes&&src+lane*group<blocks;++lane){
                int pos=(src+lane*group+j)*32,at=r*blocks+slot++;
                auto input=[&](int i){return pos>=k?0.f:__bfloat162float(h[r*k+pos+i]);};
                float peak=0.f;
                for(int i=0;i<32;++i)peak=std::max(peak,std::abs(input(i)));
                float m=peak/127.f,inv=peak>0.f?127.f/peak:0.f;
                need(sc[G+at]==m,"scale");int sum=0;
                for(int i=0;i<32;++i){int v=int(std::nearbyint(input(i)*inv));sum+=v;need(qs[G+at*32+i]==v,"code");}
                need(su[G+at]==m*sum,"sum");
            }
        }
        need(slot==blocks,"slots");
    }
    int packed=0,jobs=0;
    for(int e=0;e<E;++e)for(int j=0;j<a;++j)if(ids[j]==e){
        need(ints[G+a+packed]==j/K&&ints[G+2*a+j]==packed,"mapping");
        if(jobs==0||ints[G+3*a+jobs-1]!=e||packed-ints[G+4*a+jobs-1]==plan.job_columns){
            need(ints[G+3*a+jobs]==e&&ints[G+4*a+jobs]==packed,"job");
            int remaining=std::count(ids.begin()+j,ids.end(),e);
            need(ints[G+5*a+jobs]==std::min(plan.job_columns,remaining),"job length");++jobs;
        }
        ++packed;
    }
    need(packed==a&&ints[G+6*a]==jobs,"job total");
    for(int i=0;i<37;++i)need(ints[G+6*a+1+i]==0,"tickets");
    if(ns) race(names,ns,64,rng,stream,tag,go,[](){});
}
int run(int ns,int seed){
    cudaStream_t s;CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));io=s;
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
    for(bool p:{false,true})for(int shape:{0,1,2})for(int group:{1,2,4}){
        for(int t:{1,2,3,4,5,6,7,8,9,10,11,12})trial(512,10,768,t,group,shape,p,ns,seed,s);
        if(shape==0)for(int e:{257,320,383,448,511})for(int t:{1,4,7,13,16})trial(e,8,2016,t,group,shape,p,ns,seed,s);
        if(shape==2)for(int k:{704,1024,1280,2304,3584,4096,5120,8192,12288,16384})for(int t:{2,5,8,16})trial(384,8,k,t,group,shape,p,ns,seed,s);
        for(int k:{1,7,8,9,16,24,32})for(int t:{1,3,4})trial(257,k,2016,t,group,shape,p,ns,seed,s);
    }
    CU(cudaStreamDestroy(s));std::fprintf(stderr,"PASS stock ids, weights, plan, tickets, R8 codes, sums, guards and CPU reference.\n");return 0;
}
}
