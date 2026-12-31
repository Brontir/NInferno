// Check rank and padding independently of CUDA. Build with high-quality IEEE comparisons.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <vector>
constexpr int K=16;
constexpr float taken=std::numeric_limits<float>::infinity();
constexpr float tiny=std::numeric_limits<float>::denorm_min();
int examples=0;std::int64_t targets=0;
void verify(std::vector<float> h) {
    ++examples;
    const int size=static_cast<int>(h.size());
    std::vector<int> order;
    for(int s=0;s<size;++s)if(h[s]!=taken)order.push_back(s);
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return h[a]<h[b];});
    h.resize(size+((-size)&(K-1)),taken);
    if(h.size()>1024||h.size()%K)std::abort();
    for(int expected=0;expected<int(order.size());++expected){
        const int sl=order[expected],base=sl&~(K-1);
        const float own=h[sl];
        int rank=0;
        for(int o=0;o<base;o+=K)for(int i=0;i<K;++i)rank+=h[o+i]<=own;
        for(int i=0;i<K;++i){
            float other=h[base+i];
            rank+=other<own||(other==own&&base+i<sl);
        }
        for(int o=base+K;o<size;o+=K)for(int i=0;i<K;++i)rank+=h[o+i]<own;
        if(rank!=expected)std::abort();
        ++targets;
    }
}
void enumerate(std::vector<float>& h,int pos=0){
    if(pos==h.size()){verify(h);return;}
    for(float f:{-1.f,-0.f,+0.f,1.f,0x1.000002p0F,taken}){
        h[pos]=f;
        enumerate(h,pos+1);
    }
}
int main(){
    for(int n=1;n<=6;++n){std::vector<float> h(n);enumerate(h);}
    std::printf("PASS small %d\n",examples);
    std::mt19937 rng(368127);
    const float values[]={-1.f,-0.f,0.f,0.f,tiny,2*tiny,1.f,0x1.000002p0F,0x1.000004p0F,1.e30f,taken};
    for(int n=1;n<=1024;++n){
        std::vector<float> h(n);
        for(float& x:h)x=values[rng()%11];
        verify(h);
    }
    std::printf("PASS all %d vectors %lld ranks\n",examples,static_cast<long long>(targets));
}
