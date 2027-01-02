// Compile against the modified tree with -std=c++20 -Isrc.
#include "ops/generic/generic_wide_shape.h"
#include <cstdio>
#include <vector>
#include <cassert>
namespace g=ninferno::ops::detail::generic;
int main(){
    long cases=0,changed=0;
    for(int sms=1;sms<=256;++sms)for(int c:{32,64,96})for(int units=1;units<=sms;++units){
        g::WideGrid w{};
        w.whole=3;w.row_units=units+3;w.column_units=1;w.columns=c;
        const auto q=g::wide_collect_launch(w,sms);
        const int rows=units*g::kWideWarps;
        assert(q.ctas<=sms&&q.warps>=1&&q.warps<=g::kWideWarps&&q.groups>0);
        const int parts=c/16;
        const bool active=c>32&&rows*parts<=sms*4;
        if(active){assert(q.groups==parts&&q.warps<=4);++changed;}
        else assert(q.groups==(rows*g::wide_collect_groups(c)<=sms*g::kWideWarps?g::wide_collect_groups(c):1));
        assert((q.ctas-1)*q.warps<rows*q.groups);
        assert(rows*q.groups<=q.ctas*q.warps);
        std::vector<unsigned char> marks(rows*parts);
        for(int i=0;i<q.ctas*q.warps;++i){
            if(i>=rows*q.groups)continue;
            int id=i/(q.groups*g::kWideWarps);
            int warp=i%g::kWideWarps;
            int group=i/g::kWideWarps%q.groups;
            for(int j=0;j<parts/q.groups;++j){
                int pos=(id*g::kWideWarps+warp)*parts+group*(parts/q.groups)+j;
                assert(pos<int(marks.size())&&!marks[pos]);marks[pos]=1;
            }
        }
        for(auto f:marks)assert(f==1);
        ++cases;
    }
    std::printf("PASS %ld collector mappings, %ld changed\n",cases,changed);
}
