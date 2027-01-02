#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <algorithm>
#include <vector>
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
namespace ninferno::ops {
#include "kernels.cuh"
#define CK(expr) do{auto e=(expr);if(e!=cudaSuccess){std::fprintf(stderr,"L%d %s: %s\n",__LINE__,#expr,cudaGetErrorString(e));std::exit(2);}}while(0)
using B=__nv_bfloat16;
using std::vector;
template<class T> T* device(const vector<T>& v,cudaStream_t stream){
 T* result=nullptr;
 CK(cudaMalloc(&result,v.size()*sizeof(T)));
 CK(cudaMemcpyAsync(result,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice,stream));
 return result;
}
template<int H,int R>
void trial(int row_columns,int n,int sms,int seed,cudaStream_t stream){
    const int max_keys=n*512-13,heads=H,rows=1,top_k=2048;
    const int cols=row_columns,d=kDim;
    vector<B> q(cols*H*d,B(0.f)),w(cols*H),keys(max_keys*d);
    vector<int> pos(cols);
    auto feature=[&](int c,int h){return (seed+19*h+17*c)%d;};
    auto value=[&](int j,int i){return (j*7+i*19+j/19+seed)%31-15;};
    for(int c=0;c<cols;++c){
       pos[c]=max_keys-cols+c;
       for(int h=0;h<H;++h){
          q[(c*H+h)*d+feature(c,h)]=B(1.f);
          w[c*H+h]=B(float(h+1));
       }
    }
    for(int j=0;j<max_keys;++j)for(int i=0;i<d;++i)keys[j*d+i]=B(float(value(j,i)));
    vector<float> out(cols*max_keys+32,-999.f);
    auto pq=device(q,stream),pw=device(w,stream),pk=device(keys,stream);
    auto pp=device(pos,stream);
    auto po=device(out,stream);
    Gemma4KvAddress a{max_keys,std::int64_t(max_keys)*d,nullptr,0,nullptr,nullptr};
#ifdef NEGATIVE
#include "before.inl"
#else
#include "fixed.inl"
#endif
    const bool expected_pair=NINFERNO_BUILD_ARCH>=80 && n>sms && n<=2*sms;
    const bool compact=n<=sms;
    const auto normal=compact?score_mma_kernel<H,R,2>:score_mma_kernel<H,R,8>;
    const bool paired=score!=normal;
    std::fprintf(stderr,"H=%d row_tiles=%d n=%d sms=%d paired=%d expected=%d\n",H,R,n,sms,paired,expected_pair);
    cudaFuncAttributes attr{};
    CK(cudaFuncGetAttributes(&attr,score));
    score<<<grid,128,0,stream>>>(pq,pw,.125f,H,pp,cols,0,cols,groups,a,pk,top_k,po,max_keys);
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(out.data(),po,out.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
    CK(cudaStreamSynchronize(stream));
    if(paired!=expected_pair||grid.x!=unsigned(compact?(max_keys+127)/128:n)||grid.y!=1)std::exit(6);
    for(size_t j=0;j<out.size();++j){
       int c=int(j/max_keys),col=int(j%max_keys);
       float expected=-999.f;
       if(c<cols&&col<=pos[c]){
          expected=0;
          for(int h=0;h<H;++h)expected+=.125f*(h+1)*std::max(0,value(col,feature(c,h)));
       }
       if(out[j]!=expected){std::fprintf(stderr,"bad output idx=%zu ref=%f got=%f\n",j,expected,out[j]);std::exit(3);}
    }
    printf("%d,%d,%d,%d,%d,%d,%d,%d,%zu,%zu\n",NINFERNO_BUILD_ARCH,sms,H,cols,n,paired,attr.binaryVersion,attr.numRegs,attr.sharedSizeBytes,out.size());
    CK(cudaFree(pq));CK(cudaFree(pw));CK(cudaFree(pk));CK(cudaFree(pp));CK(cudaFree(po));
}
void run(int seed){
 cudaDeviceProp dev{};
 CK(cudaGetDeviceProperties(&dev,0));
 int sms=dev.multiProcessorCount;
 if(dev.major*10+dev.minor!=NINFERNO_BUILD_ARCH||sms<17)std::exit(4);
 cudaStream_t stream;
 CK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
 printf("arch,sms,heads,width,unexpanded,paired,binary,registers,smem,checked\n");
 for(int n:{sms+1,sms,2*sms,2*sms+1}){
    trial<4,1>(4,n,sms,seed,stream);trial<4,2>(5,n,sms,seed,stream);trial<8,1>(2,n,sms,seed,stream);
 }
 CK(cudaStreamDestroy(stream));
}
}
int main(int argc,char** argv){ninferno::ops::run(argc>1?std::atoi(argv[1])%997:17);}
