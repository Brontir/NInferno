#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include "host_guard.inl"
struct dim3{unsigned x,y;dim3(int a,int b):x(a),y(b){}};
constexpr int kMmaRows=64,kMmaKeys=64,kMmaKeyTiles=8;
template<int H,int R,int S=8,bool StagePair=false> int score_mma_kernel(){
 return H*1000+R*100+10*S+StagePair;
}
int main(){
 int tested=0,bad=0;
 for(int sms=20;sms<=192;sms+=4)for(int heads:{4,8})for(int row_columns=1;row_columns<=9;++row_columns)
 for(int rows:{1,2})for(int n:{sms-1,sms,sms+1,2*sms,2*sms+1}){
    int max_keys=n*512-13,top_k=2048;
#ifdef NEGATIVE
#include "before.inl"
#else
#include "fixed.inl"
#endif
    const int numblocks=n*rows*((row_columns*heads+63)/64);
    const int r=row_columns*heads<=16?1:row_columns*heads<=32&&heads==4?2:4;
    const bool paired=r<4 && numblocks>sms && numblocks<=2*sms && NINFERNO_BUILD_ARCH>=80;
    const int expected=heads*1000+r*100+10*(numblocks<=sms?2:8)+paired;
    ++tested;
    if(expected!=score())++bad;
 }
 std::printf("SM%d host cases=%d wrong=%d\n",NINFERNO_BUILD_ARCH,tested,bad);
 return bad?1:0;
}
