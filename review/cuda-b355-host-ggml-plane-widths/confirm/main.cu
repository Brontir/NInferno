#include <algorithm>
#include <chrono>
#include <fstream>
#include <random>
#include <string>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <vector>
#include <stdexcept>
#include <cuda_runtime.h>
#include "engine.cuh"
using namespace ninferno;
using U=std::uint8_t;
using Clock=std::chrono::steady_clock;
volatile unsigned checksum=0;
void need(bool x,const char* why){if(!x)throw std::runtime_error(why);}
template<typename Fn>
void trial(const std::string& tag,int ns,std::mt19937& rng,Fn run){
    const auto time=[&](char arm){
        auto t=Clock::now();
        unsigned x=run(arm);
        auto u=Clock::now();
        checksum=x;
        return std::chrono::duration<double,std::micro>(u-t).count();
    };
    for(char c:std::string("ARB"))for(int i=0;i<2;++i)time(c);
    std::string order="RB";
    for(int sample=0;sample<ns;++sample){
        std::shuffle(order.begin(),order.end(),rng);
        for(char key:order){
            double a1,b1,a2,b2;
            if(rng()&1){a1=time('A');b1=time(key);b2=time(key);a2=time('A');}
            else {b1=time(key);a1=time('A');a2=time('A');b2=time(key);}
            std::printf("%s,%c,%d,%.5f,%.5f,%.5f,%.5f\n",tag.c_str(),key,sample,a1,b1,b2,a2);
        }
    }
}
void print_device(){
    cudaDeviceProp p{};
    need(cudaGetDeviceProperties(&p,0)==cudaSuccess,"host label");
    std::ifstream fi("/proc/cpuinfo");std::string line,model="unknown";
    while(std::getline(fi,line))if(line.starts_with("model name")){model=line.substr(line.find(':')+2);break;}
    std::fprintf(stderr,"%s sm%d%d | host %s\n",p.name,p.major,p.minor,model.c_str());
    std::puts("format,k,rows,seed,arm,sample,a1_us,b1_us,b2_us,a2_us");
}
#include <basalt/ggml/ggml.h>
#include <bit>
#include <cmath>
std::vector<U> act(const ggml_type_traits_cpu* dot,int k,std::mt19937& rng){
    need(dot&&dot->vec_dot,"dot");
    auto* traits=ggml_get_type_traits_cpu(dot->vec_dot_type);
    std::vector<float> x(k);
    for(auto& v:x)v=(int(rng()%2049)-1024)*0.0009765625f;
    std::vector<U> y(ggml_row_size(dot->vec_dot_type,k));
    traits->from_float(x.data(),y.data(),k);
    return y;
}
void bench(QType f,int k,int n,int seed,int ns){
    std::mt19937 rng(seed+k+n);
    auto r=ggml_block_ranges(f);
    const int blocks=k/ggml_block_values(f),stride=blocks*r.size;
    const auto type=static_cast<ggml_type>(format_facts(f).ggml_type);
    auto* dot=ggml_get_type_traits_cpu(type);
    auto y=act(dot,k,rng);
    need(ggml_row_size(type,k)==size_t(stride),"row capacity");
    std::vector<U> gold(stride*n),c(gold.size()+32),h(c),d(c),out(stride+32);
    std::vector<float> target(n);
    for(auto& x:gold)x=U(rng());
    int cb=r.code_end-r.code_begin,hb=r.high_end-r.high_begin,db=r.d_end-r.d_begin;
    auto* a=c.data()+16;auto* b=h.data()+7;auto* z=d.data()+1;
    for(int i=0;i<blocks*n;i++){
        auto* src=gold.data()+r.size*i;
        for(unsigned j=r.d_begin;j<r.halves_end;j+=2){src[j]=0;src[j+1]=0x34;}
        std::copy(src+r.code_begin,src+r.code_end,a+i*cb);
        std::copy(src+r.high_begin,src+r.high_end,b+i*hb);
        std::copy(src+r.d_begin,src+r.d_end,z+i*db);
    }
    for(int i=0;i<n;++i){
        
        dot->vec_dot(k,&target[i],0,gold.data()+i*stride,0,y.data(),0,1);
    }
    auto run=[&](char key,bool consume,bool verify=false){
        auto fn=key=='B'?ggml_published_row:old_publish;
        auto* bytes=out.data()+8;
        unsigned sum=0;
        for(int i=0;i<n;++i){
            if(verify)std::fill(out.begin(),out.end(),0x41);
            fn(f,QuantLayout::GgmlPlanes,k,a,b,z,i,bytes);
            if(consume){
                float value=0;
                dot->vec_dot(k,&value,0,bytes,0,y.data(),0,1);
                sum+=std::bit_cast<unsigned>(value);
                if(verify)need(std::isfinite(value)&&value==target[i],"dot result");
            }else sum+=bytes[0]+bytes[stride-1];
            if(verify){
                need(std::equal(bytes,bytes+stride,gold.data()+i*stride),"recoded row");
                for(int j=0;j<8;++j)need(out[j]==0x41,"prefix");
                for(int j=8+stride;j<int(out.size());j++)need(out[j]==0x41,"suffix");
            }
        }
        return sum;
    };
    need(run('A',true,true)==run('B',true,true),"sum");
    if(ns)for(bool consume:{false,true})trial(std::string(consume?"dot":"pack")+std::string(format_facts(f).name)+","+std::to_string(k)+","+std::to_string(n)+","+std::to_string(seed),ns,rng,[&](char c){return run(c,consume);});
}
int main(int argc,char**argv){
    print_device();
    int ns=std::stoi(argv[1]),seed=std::stoi(argv[2]);
    for(auto f:{QType::GGML_Q5_0,QType::GGML_Q5_1,QType::GGML_IQ4_NL,QType::GGML_IQ4_XS,QType::GGML_Q2_K,QType::GGML_Q3_K,QType::GGML_Q6_K})for(int k:{768,1536,2816,4096})for(int n:{256,2048})bench(f,k,n,seed,ns);
    std::fprintf(stderr,"PASS independent bytes and real GGML vec_dot comparison.\n");
    return 0;
}
