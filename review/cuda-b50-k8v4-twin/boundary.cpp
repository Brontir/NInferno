#include <cstdio>
#include "ops/softmax_attention/dense/causal_cache/prompt/schedule.h"
using namespace ninferno::ops;
int main() {
    constexpr int n = 2900 + 1024 + 64, w = 17;
    for (auto g : {std::pair{8,2}, std::pair{16,2}, std::pair{16,4}, std::pair{24,4}}) {
        const auto [q,k] = g;
        const int blocks = kCausalPromptCuts.count(n,k);
        const int wave = div_up(q / k * w,32) * k * blocks;
        for (int sm : {wave - 1, wave}) {
            const auto space = std::min(causal_prompt_workspace_bytes(q,k,w,n,sm),
                                        causal_prompt_partial_bytes(q,w,blocks));
            const auto s = causal_prompt_schedule(kK8v4PromptCtas,q,k,w,n,sm,space);
            const int grid = div_up(q / k * (w - s.swept),32) * k * s.at_once;
            std::printf("%d/%d sm %d wave %d grid %d swept %d at_once %d blocks %d\n",
                        q,k,sm,wave,grid,s.swept,s.at_once,blocks);
            if(s.swept != 0 || grid != wave || s.at_once != blocks) return 1;
        }
    }
}
