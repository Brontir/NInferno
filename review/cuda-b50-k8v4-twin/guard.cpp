#include <cstdio>
#include "ops/softmax_attention/dense/causal_cache/prompt/schedule.h"
using namespace ninferno::ops;
int main(){
    long long total=0,different=0,admitted=0,oldcost=0;
    for(auto g:{std::pair{8,2},std::pair{16,2},std::pair{16,4},std::pair{24,4}}){
        auto [q,k]=g;
        for(int sm:{20,30,34,38,46,54,60,70,76,80,82,84,108,128,170}){
            for(int w=1;w<=1024;++w)for(int h:{0,64,256,512,1024,2048,4096,8192,16384,24576}){
                const int n=h+w;
                const int blocks=kCausalPromptCuts.count(n,k);
                const auto full=causal_prompt_workspace_bytes(q,k,w,n,sm);
                for(auto space : {full,causal_prompt_state_bytes(q,w),causal_prompt_partial_bytes(q,w,blocks)}){
                    auto a=causal_prompt_schedule(kFp8PromptCtas,q,k,w,n,sm,space);
                    auto b=causal_prompt_schedule(kK8v4PromptCtas,q,k,w,n,sm,space);
                    ++total;
                    if(a.swept!=b.swept||a.half_slots!=b.half_slots||a.at_once!=b.at_once){
                       if(different<5)printf("mismatch q%d k%d sm%d w%d h%d blocks%d space%llu A%d/%d/%d B%d/%d/%d\n",q,k,sm,w,h,blocks,(unsigned long long)space,a.swept,a.half_slots,a.at_once,b.swept,b.half_slots,b.at_once);
                       ++different;
                    }
                    if(a.cost!=b.cost)++oldcost;
                    if(w==b.swept|| !causal_prompt_few(kK8v4PromptCtas,q,k,w-b.swept,b.at_once,sm))continue;
                    if(div_up(q/k*(w-b.swept),16)*k*b.at_once>sm)return 1;
                    ++admitted;
                }
            }
        }
    }
    printf("total=%lld changed=%lld cost=%lld admitted=%lld\n",total,different,oldcost,admitted);
}
