#include "models/qwen3_5/program/round_buffers.h"
#include "ninferno/ops/speculative_round.h"
#include <cuda_runtime.h>
#include <array>
#include <new>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <climits>
using namespace ninferno;
using namespace ninferno::models::qwen3_5;
#define CHECK(x) do { if(!(x)){fprintf(stderr,"%s failed at %d\n",#x,__LINE__);std::exit(2);} } while(0)
#define CK(x) do{auto rc=(x);if(rc!=cudaSuccess){fprintf(stderr,"%s: %s (%d)\n",#x,cudaGetErrorString(rc),__LINE__);std::exit(3);}}while(0)
constexpr int stride=131072,width=8,batch=4,columns=width*batch;
template<class In,class Frame>void replay(Frame f,cudaStream_t s){
 In* in; CK(cudaMallocHost((void**)&in,sizeof(In))); new (in) In{};
 CHECK(reinterpret_cast<const char*>(f.sampling)==static_cast<char*>(f.ingress.data)+offsetof(In,sampling));
 CHECK(reinterpret_cast<const char*>(f.raw_columns)==static_cast<char*>(f.ingress.data)+offsetof(In,raw_columns));
 CHECK(f.ingress.bytes>=sizeof(In));
 auto logits=f.target_logits.view({stride,columns});
 auto output=f.target_argmax.view({columns});
 std::vector<unsigned short> data(stride*columns,0xbf80);
 for(int j=0;j<columns;j++){
     data[stride*j+31+j]=0x4100;
     data[stride*j+stride-2]=0x4100;
     data[stride*j+stride-1]=0x4200;
 }
 CK(cudaMemcpyAsync(logits.data,data.data(),data.size()*sizeof(unsigned short),cudaMemcpyHostToDevice,s));
 CK(cudaStreamSynchronize(s));
 cudaGraph_t graph;
 cudaGraphExec_t exe;
 CK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
 CK(cudaMemcpyAsync(f.ingress.data,in,sizeof(In),cudaMemcpyHostToDevice,s));
 ops::speculative_argmax(logits,output,stride-1,width,f.sampling,s,f.raw_columns);
 CK(cudaStreamEndCapture(s,&graph));
 CK(cudaGraphInstantiate(&exe,graph,0));
 std::array<int,columns> got{};
 for(int step=0;step<40;++step){
     *in=In{};
     for(int row=0;row<batch;row++){
         CHECK(in->raw_columns[row]==INT32_MAX);
         if(!step)continue;
         auto& c=in->sampling[row]; int mode=(step+row)%8;
         if(mode==0)c.temperature=.75f;
         if(mode==1)c.repetition_penalty=1.1f;
         if(mode==2)c.presence_penalty=-.5f;
         if(mode==3)c.frequency_penalty=.25f;
         if(mode==4)c.logit_bias=(float*)logits.data;
         if(mode==5)c.token_mask=(unsigned*)logits.data;
         if(mode==6){c.token_counts=(int*)logits.data;c.temperature=-0.0f;}
         int live=1+((step*3+row)%width);
         in->raw_columns[row]=ops::raw_winner_columns(c,live);
         CHECK(in->raw_columns[row]==(mode<6?0:live));
     }
     CK(cudaMemsetAsync(output.data,255,columns*4,s));
     CK(cudaGraphLaunch(exe,s));
     CK(cudaMemcpyAsync(got.data(),output.data,columns*4,cudaMemcpyDeviceToHost,s));
     CK(cudaStreamSynchronize(s));
     for(int col=0;col<columns;col++)CHECK(got[col]==(col%width<in->raw_columns[col/width]?31+col:-1));
 }
 CK(cudaGraphExecDestroy(exe));CK(cudaGraphDestroy(graph));CK(cudaFreeHost(in));
}
int main(){
 cudaStream_t s;CK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
 for(auto backend:{SpeculativeBackend::Mtp,SpeculativeBackend::DFlash,SpeculativeBackend::DFlash2}){
    LayoutBuilder builder;
    RoundStateSpec spec{.hidden=1536,.output_rows=stride,.batch_capacity=batch,.draft_window=width-1,.columns=columns,.backend=backend};
    auto layout=begin_round_state_layout(builder,spec);
    complete_round_state_layout(builder,layout);
    const auto bytes=builder.finish(256);
    void* memory;CK(cudaMalloc(&memory,bytes));
    {
      RoundState state({memory,bytes},layout);
      if(backend==SpeculativeBackend::Mtp) replay<MtpDecodeIngress>(state.mtp_decode->laid_out(batch,width-1,width-1),s);
      else replay<DFlashDecodeIngress>(state.dflash_decode->laid_out(batch,width-1,width-1,width),s);
    }
    CK(cudaFree(memory));
 }
 CK(cudaStreamDestroy(s));
 puts("production MTP DFlash DFlash2 graph replay 120/120 passed");
}
