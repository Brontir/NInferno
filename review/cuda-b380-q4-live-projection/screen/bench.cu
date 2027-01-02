#include "shared.h"
#include "ops/generic/generic_staged.cuh"
#include "ops/generic/generic_schedules.h"

namespace ninferno::ops {
struct QsaQueryColumns {
    int index[64], begin[8], end[8], count, ranges;
};
// Preserve the staged BF16 order: lane q owns 8q..8q+7 of each
// 32-value step, and MMA 0 precedes MMA 1 on one accumulator.
__global__ void qsa_live_projection(const __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ weight,
                                   __nv_bfloat16* __restrict__ out,QsaQueryColumns cols){
    const int lane=threadIdx.x,group=lane>>2,quad=lane&3;
    const int tiles=((cols.count+7)/8)*32;
    const int block=blockIdx.x;
    if(block>=tiles){
        // The unmodified preparation kernel may still traverse these
        // discarded inputs. Provide defined zeros in all inactive columns.
        const int col=block-tiles;
        for(int i=0;i<cols.ranges;i++)if(col>=cols.begin[i]&&col<cols.end[i])return;
        auto* raw=reinterpret_cast<uint4*>(out+512*col);
        raw[lane]=make_uint4(0,0,0,0);
        raw[lane+32]=make_uint4(0,0,0,0);
        return;
    }
    const int base=block/32*8;
    const int row=block%32*16+group;
    const int token=cols.index[min(base+group,cols.count-1)];
    const auto* src=reinterpret_cast<const uint4*>(x+2048*token+8*quad);
    const auto* mat=reinterpret_cast<const uint4*>(weight+2048*row+8*quad);
    float c0=0,c1=0,c2=0,c3=0;
#pragma unroll 16
    for(int k=0;k<64;++k){
        const uint4 a=mat[4*k],b=mat[4*k+8*256],u=src[4*k];
        mma_bf16(c0,c1,c2,c3,a.x,b.x,a.y,b.y,u.x,u.y);
        mma_bf16(c0,c1,c2,c3,a.z,b.z,a.w,b.w,u.z,u.w);
    }
    const int j=base+2*quad;
    if(j<cols.count){
        auto* y=out+512*cols.index[j]+row;
        y[0]=__float2bfloat16_rn(c0);y[8]=__float2bfloat16_rn(c2);
    }
    if(j+1<cols.count){
        auto* y=out+512*cols.index[j+1]+row;
        y[0]=__float2bfloat16_rn(c1);y[8]=__float2bfloat16_rn(c3);
    }
}

}
using namespace ninferno::ops;
using namespace ninferno::ops::detail::generic;

#include <functional>
using Launch=std::function<void(cudaStream_t)>;
struct Run{string tag;Launch fn;};
template<class S>
void stage(vector<Run>& all,int n,GemmArgs a){
    constexpr int sh=staged_shared_bytes<S>();
    auto fn=staged_kernel<S,Epilogue::Store>;
    if(sh>48*1024)ok(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,sh));
    all.push_back({"S"+to_string(n),[=](cudaStream_t s){
        fn<<<dim3(a.rows/S::kRows,(a.tokens+S::kTokens-1)/S::kTokens),S::kThreads,sh,s>>>(a);
    }});
}
template<class S>
void reg(vector<Run>& all,int n,GemmArgs a){
    all.push_back({"R"+to_string(n),[=](cudaStream_t s){
        rmma_kernel<Bf16Decoder,S,Epilogue::Store><<<dim3(a.rows/S::kRowsPerCta,(a.tokens+S::kTokensPerCta-1)/S::kTokensPerCta),S::kThreads,0,s>>>(a);
    }});
}
int main(int argc,char**argv){
    init(argc,argv);
    vector<bf> raw(512*2048);
    FILE* f=fopen("q.bin","rb");check(f!=nullptr,"file");
    check(fread(raw.data(),2,raw.size(),f)==raw.size(),"weight size");fclose(f);
    for(auto x:raw)check(std::isfinite(__bfloat162float(x)),"weight");
    Buf<bf>W(raw);
    puts("tokens,spans,live,reference,target,mode,before_us,after_us,ratio,samples");
    for(int t:{512,768,1024,1535,1792,2048,2052,2115,3072,4095,4096}){
        vector<bf> input(t*2048);
        for(auto& x:input)x=__float2bfloat16_rn((int(gen()%8193)-4096)*0.0007f);
        Buf<bf>X(input),A(t*512+16),B(t*512+16);
        GemmArgs a{};a.x=X.p;a.ldx=a.k=2048;a.tokens=t;
        a.codes=(const unsigned char*)W.p;
        a.rows=a.ld[0]=a.segment_end[0]=512;a.out[0]=A.p;
        vector<Run>all;
#define STAGE(I,R,T,M,N,S) if constexpr(I<10)stage<StagedSchedule<R,T,M,N,S>>(all,I,a);
        NINFERNO_GENERIC_STAGED_SCHEDULES(STAGE)
#undef STAGE
#define REG(I,M,K,A,N,C) if constexpr(K==1&&C==1)reg<RmmaSchedule<M,K,A,N,C>>(all,I,a);
        NINFERNO_GENERIC_RMMA_SCHEDULES(REG)
#undef REG
        vector<bf>ref;
        float best=1e10;int winner=-1,j=0;
        for(auto& run:all){
            ok(cudaMemset(A.p,0x55,A.n*2));
            run.fn(nullptr);ok(cudaGetLastError());ok(cudaDeviceSynchronize());
            auto got=A.get();
            if(j==0)ref=got;
            check(!memcmp(got.data(),ref.data(),2*A.n),"stock "+run.tag);
            Trial tr;tr.capture(run.fn);tr.run(run.fn,1,true);
            vector<float> runs;
            for(int i=0;i<5;i++)runs.push_back(tr.run(run.fn,1,true));
            float us=median(runs);
            fprintf(stderr,"%d %s %.4f\n",t,run.tag.c_str(),us);
            if(us<best){best=us;winner=j;}++j;
        }
        check(winner>=0,"winner");
        auto& current=all[winner];
        for(int spans:{1,2,4,8})for(int count:{1,2,4,7,8,9,16,24,32,48,64}){
            if(count<spans||t>spans*2051+count)continue;
            QsaQueryColumns cols{};cols.ranges=spans;
            vector<bf>expected(t*512+16);
            memset(expected.data(),0,t*1024);
            memset(expected.data()+t*512,0x55,32);
            for(int z=0;z<spans;++z){
                int first=z*count/spans,last=(z+1)*count/spans;
                int stop=(z+1)*t/spans;
                cols.begin[z]=stop-last+first;cols.end[z]=stop;
                for(int at=cols.begin[z];at<stop;at++){
                    cols.index[cols.count++]=at;
                    memcpy(expected.data()+at*512,ref.data()+at*512,1024);
                }
            }
            check(cols.count==count,"cols");
            auto now=[&](cudaStream_t s){qsa_live_projection<<<t+(count+7)/8*32,32,0,s>>>(X.p,W.p,B.p,cols);};
            now(nullptr);ok(cudaGetLastError());ok(cudaDeviceSynchronize());
            string label=to_string(t)+","+to_string(spans)+","+to_string(count)+","+current.tag+","+to_string(t>=1024);
            const auto y=B.get();
            check(!memcmp(expected.data(),y.data(),2*B.n),"selected "+label);
            bench(current.fn,now,label,1);
        }
    }
}
