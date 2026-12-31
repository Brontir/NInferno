// Local auxiliary proof of the staging map. No CUDA runtime or trace data.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
using V=std::vector<int>;
std::int64_t checks=0;
void check(const V& rows,const V& cold,int staging){
    int n=int(rows.size()), free=int(cold.size());
    V miss;
    for(int i=0;i<n;++i)if(rows[i]>0)miss.push_back(i);
    std::stable_sort(miss.begin(),miss.end(),[&](int a,int b){return rows[a]>rows[b];});
    V ra(n,-1),va(n,-1),sa(n,-1);
    int m=0;
    for(int i:miss){
        if(m<free)va[i]=cold[m];
        else if(m<free+staging)sa[i]=m-free;
        else {ra[i]=-3;continue;}
        ra[i]=m++;
    }
    V positive(rows);
    for(int& x:positive)x=std::max(x,0);
    int missed=int(miss.size()),taken=std::min(free,missed);
    if(m!=taken+std::min(missed-taken,staging))std::abort();
    for(int j=0;j<n;++j){
        if(!positive[j])continue;
        int rank=0;
        for(int i=0;i<n;++i)rank+=positive[i]>positive[j]||(positive[i]==positive[j]&&i<j);
        if(rank<free){if(va[j]!=cold[rank])std::abort();}
        else if(rank-free<staging){if(sa[j]!=rank-free)std::abort();}
        else rank=-3;
        if(rank!=ra[j])std::abort();
    }
    ++checks;
}
void expand(V& rows,int k){
    const int n=int(rows.size());
    if(k<n){
        for(int x:{-1,0,1,2,3}){rows[k]=x;expand(rows,k+1);}
        return;
    }
    for(int free=0;free<=n;++free){
        V cold(free);std::iota(cold.rbegin(),cold.rend(),0);
        for(int staging=0;staging<=n;++staging)check(rows,cold,staging);
    }
}
int main(){
    for(int n=1;n<=6;++n){V rows(n);expand(rows,0);}
    auto nsmall=checks;
    std::mt19937 rng(9531);
    int widest=0;
    for(int n:{7,8,31,32,33,63,64,65,127,128,255,256,257,511,512,513,1024}){
        for(int t=0;t<500;++t){
            V rows(n),cold(n);
            for(auto& x:rows)x=int(rng()%(t%2?7:500))-1;
            std::iota(cold.begin(),cold.end(),0);
            std::shuffle(cold.begin(),cold.end(),rng);
            cold.resize(rng()%(n+1));
            check(rows,cold,rng()%(n+1));
        }
        widest=n;
    }
    std::printf("PASS small=%lld random=%lld widest=%d\n",static_cast<long long>(nsmall),static_cast<long long>(checks-nsmall),widest);
}
