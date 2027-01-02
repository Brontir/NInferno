#include "models/qwen3_5/program/graph_execution.h"
#include "ops/launcher/speculative_round.h"
#include "ops/common/sampling_workspace.h"
#include <iostream>
#include <vector>
#include <stdexcept>
using namespace ninferno;
int auxiliary(){
 constexpr int b=4,c=8,k=c-1,v=131072;
 DeviceContext device(0);
 auto s=device.stream;
 struct Ctx{
   struct {DeviceContext& device;} execution;
   struct {std::array<ops::SamplingConfig,8> sampling;}host_ingress;
 };
 Ctx ctx{{device},{}};
 DeviceArena a(80u*1024*1024);
 auto logits=a.alloc(DType::BF16,{v,c*b});
 auto ids=a.alloc(DType::I32,{c,b});
 auto drafts=a.alloc(DType::I32,{k,b});
 auto ext=a.alloc(DType::I32,{b});
 auto bias=a.alloc(DType::FP32,{v});
 auto mask=a.alloc(DType::I32,{v/32,c});
 auto release=a.alloc(DType::I32,{1});
 auto hist=a.alloc(DType::I32,{v,b});
 auto cfg=a.alloc_bytes(sizeof(ctx.host_ingress.sampling));
 auto work=a.alloc_bytes(ops::make_sampling_workspace_layout(v,c).bytes*b);
 auto lengths=a.alloc(DType::I32,{b});
 auto anchors=a.alloc(DType::I32,{b});
 auto tokens=a.alloc(DType::I32,{c,b});
 auto counts=a.alloc(DType::I32,{b});
 auto accepted=a.alloc(DType::I32,{b});
 auto put=[&](Tensor& t,const auto& values){
   if(t.bytes()!=values.size()*sizeof(values[0]))throw std::runtime_error("upload size");
   CUDA_CHECK(cudaMemcpyAsync(t.data,values.data(),t.bytes(),cudaMemcpyHostToDevice,s));
   device.synchronize();
 };
 std::vector<std::uint16_t> x(v*c*b,0);
 for(int i=0;i<c*b;i++){x[i*v+3]=0x4000;x[i*v+6]=0x3fc0;}
 put(logits,x);
 put(ids,std::vector<int>(c*b,3));
 put(drafts,std::vector<int>(k*b,3));
 put(ext,std::vector<int>(b,k));
 std::vector<float> z(v);z[6]=8;put(bias,z);
 std::vector<int> allowed(v/32*c,0);
 for(int j=0;j<c;j++)allowed[v/32*j]=1<<6;
 put(mask,allowed);put(release,std::vector<int>(1,2));
 std::vector<int> init(v*b,0);
 for(int i=0;i<b;i++)init[i*v+3]=1;
 auto capture=[&](DecodeGraphDefinition& d){
    d.capture(s,[&]{
       ops::detail::speculative_accept_greedy_drafts_launch(ids,logits,drafts,ext,lengths,anchors,tokens,counts,accepted,v,
           static_cast<const ops::SamplingConfig*>(cfg.data),work,s,nullptr);
    });
 };
 DecodeGraphDefinition a1,a2;
 capture(a1);capture(a2);
 DecodeGraphExecutable exec;
 exec.instantiate(a1);exec.upload(s);
 int checks=0;
 for(int profile:{1,2,1}){
    if(checks)exec.update(profile==1?a1:a2);
    if(exec.pair_rows()!=(profile==1?b:0))throw std::runtime_error("eligibility");
    for(int mode:{0,1,0,2,0,3,0,4,0,5,0,6,0,7,0}){
       auto& host=ctx.host_ingress.sampling;
       for(int i=0;i<b;i++){
          host[i]={};host[i].token_counts=static_cast<int*>(hist.data)+v*i;
       }
       auto& t=host[b-1];
       switch(mode){
        case 1:t.presence_penalty=2;break;
        case 2:t.frequency_penalty=2;break;
        case 3:t.repetition_penalty=2;break;
        case 4:t.logit_bias=static_cast<const float*>(bias.data);break;
        case 5:t.token_mask=static_cast<const std::uint32_t*>(mask.data);t.token_mask_words=v/32;t.token_mask_release=static_cast<const std::uint32_t*>(release.data);t.token_mask_epoch=2;break;
        case 6:t.temperature=4;t.top_k=20;t.seed=997;break;
        case 7:t.token_counts=nullptr;t.temperature=-0.0F;break;
       }
       host[b].temperature=1;
       CUDA_CHECK(cudaMemcpyAsync(cfg.data,host.data(),sizeof(host),cudaMemcpyHostToDevice,s));
       device.synchronize();
       std::vector<int> gold;
       for(int arm:{0,1}){
         put(hist,init);
         CUDA_CHECK(cudaMemsetAsync(work.data,0,work.bytes,s));
         for(auto* q:{&lengths,&anchors,&tokens,&counts,&accepted})
            CUDA_CHECK(cudaMemsetAsync(q->data,0x55,q->bytes(),s));
         CUDA_CHECK(cudaMemsetAsync(lengths.data,0,lengths.bytes(),s));
         if(arm)ninferno::models::qwen3_5::execution::run_prepared(ctx,&exec,[]{throw std::runtime_error("eager");});
         else exec.launch(s);
         std::vector<int> got;
         for(auto* q:{&anchors,&lengths,&tokens,&counts,&accepted,&hist}){
            std::vector<int> a(q->bytes()/4);
            CUDA_CHECK(cudaMemcpyAsync(a.data(),q->data,q->bytes(),cudaMemcpyDeviceToHost,s));
            device.synchronize();
            got.insert(got.end(),a.begin(),a.end());
         }
         if((mode==0||mode==7)&&got[b-1]!=3)throw std::runtime_error("raw winner");
         if(mode>=1&&mode<=5&&got[b-1]!=6)throw std::runtime_error("adjusted winner");
         if(arm&&got!=gold)throw std::runtime_error("state changed across replay");
         if(!arm)gold=got;
       }
       ++checks;
    }
 }
 std::cout<<"acceptance parity passed, profiles a/b/a, mixed modes, histogram checks="<<checks<<"\n";
 return 0;
}
