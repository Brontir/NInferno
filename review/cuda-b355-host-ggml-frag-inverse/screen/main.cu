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
void bench(QType f,int k,int n,int seed,int ns){
    int bytes=(k/ggml_block_values(f))*(f==QType::GGML_Q4_K?144:ggml_plane_bytes(f).code);
    std::vector<U> gold(n*bytes),input(n*bytes+32),out(bytes+32);
    std::mt19937 rng(seed+k+n);
    for(auto& x:gold)x=U(rng());
    for(int i=0;i<n;++i)old_row(f,k,gold.data()+i*bytes,input.data()+3+i*bytes,true);
    auto run=[&](char key,bool check=false){
        auto fn=key=='B'?ggml_frag_row:old_row;
        unsigned sum=0;
        for(int i=0;i<n;++i){
            if(check)std::fill(out.begin(),out.end(),0x41);
            fn(f,k,input.data()+3+i*bytes,out.data()+7,false);
            sum+=out[7]+out[bytes+6];
            if(check){
                need(std::equal(out.begin()+7,out.begin()+7+bytes,gold.data()+i*bytes),"inverse");
                for(int j=0;j<7;j++)need(out[j]==0x41,"prefix");
                for(int j=7+bytes;j<int(out.size());j++)need(out[j]==0x41,"suffix");
            }
        }
        return sum;
    };
    need(run('A',true)==run('B',true),"checksum");
    if(ns)trial(std::string(format_facts(f).name)+","+std::to_string(k)+","+std::to_string(n)+","+std::to_string(seed),ns,rng,run);
}
int main(int argc,char**argv){
    print_device();
    int ns=std::stoi(argv[1]),seed=std::stoi(argv[2]);
    for(auto f:{QType::GGML_Q4_K,QType::GGML_Q4_0,QType::GGML_IQ3_XXS,QType::GGML_IQ2_S}){
        for(int b=1;b<=16;++b)bench(f,ggml_block_values(f)*b,7,seed,0);
        for(int k:{512,1024,2048,4096})for(int n:{256,4096})bench(f,k,n,seed,ns);
    }
    std::fprintf(stderr,"PASS inverse for all maps and tails, misaligned ranges, byte guards.\n");
    return 0;
}
