#include "tim.cuh"
#include <chrono>
#include <stdexcept>
#define CUDA_CHECK CK
namespace ops {
struct SamplingConfig {
    float temperature          = 0.0f; // <= 0 => greedy argmax (bit-identical to argmax())
    std::int32_t top_k         = 20;   // runtime contract is [1, kMaximumTopK]; Op caps otherwise
    float top_p                = 1.0f; // >= 1 => disabled
    float min_p                = 0.0f; // <= 0 => disabled
    float presence_penalty     = 0.0f;
    float frequency_penalty    = 0.0f;
    // 1 => off. A token in the prompt or the output: logit / penalty when positive, * penalty
    // when negative, before the presence/frequency penalties (vLLM's order). The prompt's tokens
    // carry kPromptTokenSeen in token_counts, which the output counts do not include.
    float repetition_penalty   = 1.0f;
    unsigned long long seed    = 0;
    std::int32_t* token_counts = nullptr; // device [token_domain] i32, or null
    // device [token_domain] f32 added to the raw logit first (logit_bias), or null.
    const float* logit_bias = nullptr;
    // token_logprobs(): -1 => off, else the number of most likely tokens it reports, in
    // [0, kMaximumTopLogprobs]. sample() ignores it.
    std::int32_t logprobs = -1;
    const std::uint32_t* token_mask         = nullptr; // [columns, token_mask_words], or null
    const std::uint32_t* token_mask_release = nullptr; // release counter, required with a mask
    std::uint32_t* token_mask_fault         = nullptr; // optional wait-bound fault flag
    // Optional counter the host advances while it is still computing masks (device-mapped host
    // memory, read only once a wait is already long). Each advance renews the wait bound.
    const std::uint32_t* token_mask_progress = nullptr;
    std::uint32_t token_mask_epoch           = 0;
    std::int32_t token_mask_words            = 0; // >= ceil(token_domain / 32) with a mask
};
}
constexpr unsigned kMaximumConcurrency=8;
struct ConfigCopies {
    struct Entry {
        void* to;
        unsigned char bytes[sizeof(ops::SamplingConfig)];
    };
    Entry entries[kMaximumConcurrency];
};
__global__ void publish_configs(const __grid_constant__ ConfigCopies list){
 const auto& item=list.entries[blockIdx.x];
 for(unsigned i=threadIdx.x;i<sizeof(item.bytes);i+=blockDim.x)
   static_cast<unsigned char*>(item.to)[i]=item.bytes[i];
}
void publish_prefill_configs(const ConfigCopies& copies,unsigned count,cudaStream_t stream){
 if(!count)return;
 if(count>kMaximumConcurrency)throw std::invalid_argument("too many sampling configurations");
 if(count==1){
   auto& item=copies.entries[0];
   CUDA_CHECK(cudaMemcpyAsync(item.to,item.bytes,sizeof(item.bytes),cudaMemcpyHostToDevice,stream));
   return;
 }
 publish_configs<<<count,128,0,stream>>>(copies);
 CUDA_CHECK(cudaGetLastError());
}
void wall(string which,string use,Jobs fs,fn reset,fn verify,int steps=16,int iters=5){
 fprintf(stderr,"case %s %s\n",which.c_str(),use.c_str());
 vector<Graph*> gs;
 for(auto& p:fs){reset();p.second();finish();verify();}
 cudaEvent_t a,b;CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
 vector<int> p(fs.size());iota(p.begin(),p.end(),0);
 auto timeone=[&](int i){
   fs[i].second();
   finish();
   auto begin=chrono::steady_clock::now();
   for(int j=0;j<iters;j++)fs[i].second();
   finish();
   return chrono::duration<double,micro>(chrono::steady_clock::now()-begin).count()/iters;
 };
 for(int i:p)timeone(i);
 for(int j=0;j<ns;++j){
   shuffle(p.begin(),p.end(),rng);
   for(int side=0;side<2;side++){
     for(int i:p) printf("%s,%s,%d,%d,%d,%s,%.7f\n",which.c_str(),use.c_str(),seed,j,side,fs[i].first.c_str(),timeone(i));
     reverse(p.begin(),p.end());
   }
 }
 fflush(stdout);for(auto g:gs)delete g;CK(cudaEventDestroy(a));CK(cudaEventDestroy(b));
}

void test(int count,int shuffle_mode){
 constexpr size_t w=sizeof(ops::SamplingConfig);
 Buf<unsigned char> data(10*w);
 fill(data.cpu.begin(),data.cpu.end(),0xa5);
 vector<int> perm(8);iota(perm.begin(),perm.end(),0);
 if(shuffle_mode==1)reverse(perm.begin(),perm.end());
 if(shuffle_mode==2)shuffle(perm.begin(),perm.end(),rng);
 vector<ops::SamplingConfig> configs(8);
 for(int i=0;i<8;i++){
   auto& c=configs[i];c.token_mask_epoch=rng();c.token_mask_words=431;c.seed=rng();c.temperature=i;
   c.token_mask_release=reinterpret_cast<unsigned*>(data.d+(1+i)*w);
   c.token_mask=reinterpret_cast<unsigned*>(data.d+i*w);
 }
 auto dest=[&](int i){return data.d+(1+perm[i])*w;};
 auto reset=[&]{data.put();};
 auto validate=[&]{
   auto want=data.cpu;
   for(int j=0;j<count;j++)memcpy(want.data()+(perm[j]+1)*w,&configs[j],w);
   auto got=data.cpu;CK(cudaMemcpy(got.data(),data.d,got.size(),cudaMemcpyDeviceToHost));EQ(got==want,count);
 };
 fn stock=[&]{
   for(int j=0;j<count;j++)CK(cudaMemcpyAsync(dest(j),&configs[j],w,cudaMemcpyHostToDevice,ST));
 };
 fn proposed=[&]{
   ConfigCopies list{};
   for(int j=0;j<count;j++){
     auto& a=list.entries[j];a.to=dest(j);memcpy(a.bytes,&configs[j],w);
   }
   publish_prefill_configs(list,count,ST);
 };
 wall("publish",to_string(count)+"-"+to_string(shuffle_mode),{{"stock",stock},{"packed",proposed}},reset,validate,1,29);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int b=1;b<=8;b++)for(int s=0;s<3;s++)test(b,s);
}
