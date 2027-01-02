
#include "tim.cuh"
#include <stdexcept>
#define CUDA_CHECK CK
void measure(string key,string use,Jobs fs,int loops){
 cudaEvent_t a,b;CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
 vector<int> p(fs.size());iota(p.begin(),p.end(),0);
 auto timeone=[&](int i){
   fs[i].second();finish();
   CK(cudaEventRecord(a,ST));
   for(int j=0;j<loops;j++)fs[i].second();
   CK(cudaEventRecord(b,ST));CK(cudaEventSynchronize(b));float t;CK(cudaEventElapsedTime(&t,a,b));return 1000*t/loops;
 };
 for(int i:p)timeone(i);
 for(int j=0;j<ns;++j){
   shuffle(p.begin(),p.end(),rng);
   for(int side=0;side<2;side++){
     for(int i:p) printf("%s,%s,%d,%d,%d,%s,%.7f\n",key.c_str(),use.c_str(),seed,j,side,fs[i].first.c_str(),timeone(i));
     reverse(p.begin(),p.end());
   }
 }
 fflush(stdout);CK(cudaEventDestroy(a));CK(cudaEventDestroy(b));
}
#include <cstddef>
constexpr std::size_t kAuxKeys  = 256;
constexpr std::size_t kTailKeyB = 128 * 4 * 2;

struct SyncArgs {
    float* plane;
    std::int64_t slot_stride; // floats
    std::int64_t aux_offset;  // floats
    const std::int32_t* slots;
    const std::int32_t* token_slots; // of the working token history
    const std::int32_t* rows;
    std::int32_t* tokens;
    std::byte* tails;
    std::size_t layer_bytes;
    std::size_t key_bytes; // a layer's keys block (aligned), then its [3, rows], then its [1, rows]
    std::size_t pos_bytes;
    int layer_begin; // synced layers [layer_begin, layer_end)
    int layer_end;
    int bound_layers;
    int axes;
    bool tokens_too;
};

template <bool Store, bool Split>
__device__ __forceinline__ void sync_layer(SyncArgs a, int b, int part, int step,
                                           float* saved = nullptr) {
    const int slot = a.slots[b];
    const int row  = a.rows[b];
    if (slot < 0 || row < 0) { return; }
    auto* aux = reinterpret_cast<std::byte*>(
        (saved ? saved : a.plane + std::int64_t(slot) * a.slot_stride) + a.aux_offset);
    auto* aux_tokens = reinterpret_cast<std::int32_t*>(aux);
    if (a.tokens_too && (!Split || part == 0) && threadIdx.x < 2) {
        if constexpr (Store) {
            aux_tokens[threadIdx.x] = a.tokens[2 * a.token_slots[b] + threadIdx.x];
        } else {
            a.tokens[2 * a.token_slots[b] + threadIdx.x] = aux_tokens[threadIdx.x];
        }
    }
    auto* aux_pos = reinterpret_cast<std::int32_t*>(aux + kAuxKeys + kTailKeyB * a.bound_layers);
    for (int l = a.layer_begin + (Split ? part : 0); l < a.layer_end; l += Split ? step : 1) {
        std::byte* layer = a.tails + std::size_t(l) * a.layer_bytes;
        auto* keys       = reinterpret_cast<std::uint32_t*>(layer + std::size_t(row) * kTailKeyB);
        auto* aux_keys   = reinterpret_cast<std::uint32_t*>(aux + kAuxKeys + kTailKeyB * l);
        for (int i = threadIdx.x; i < int(kTailKeyB / 4); i += blockDim.x) {
            if constexpr (Store) {
                aux_keys[i] = keys[i];
            } else {
                keys[i] = aux_keys[i];
            }
        }
        auto* pos3 = reinterpret_cast<std::int32_t*>(layer + a.key_bytes) + 3 * row;
        auto* pos1 = reinterpret_cast<std::int32_t*>(layer + a.key_bytes + a.pos_bytes) + row;
        if (threadIdx.x < 3) {
            std::int32_t* p = aux_pos + 3 * l + threadIdx.x;
            if constexpr (Store) {
                *p = a.axes == 3 ? pos3[threadIdx.x] : pos1[0];
            } else {
                pos3[threadIdx.x] = *p;
                if (threadIdx.x == 0) { pos1[0] = *p; }
            }
        }
    }
}

template <bool Store, bool Split>
__global__ void state_sync_kernel(SyncArgs a) {
    sync_layer<Store, Split>(a, blockIdx.x, blockIdx.y, gridDim.y);
}


// On a prompt with no intermediate image, the final two tokens are known
// on the host. Carry them through the store instead of staging an H2D copy.
struct Qwen4TokenTail {
    int latest, previous;
};

struct Qwen4Sources {
    int from[8];
};

// Each row reads the old slot, including its auxiliary history. The caller
// checked that no written slot is an input to any other row in this grid.
__global__ void bring_histories(SyncArgs a, Qwen4Sources sources, int stripes) {
    const int b = blockIdx.y;
    const int dest = a.slots[b];
    const int src = sources.from[b];
    if (src < 0 || dest < 0) return;
    auto* input = a.plane + src * a.slot_stride;
    if (blockIdx.x < stripes) {
        if (src == dest) return;
        auto* output = a.plane + dest * a.slot_stride;
        for (auto k = blockIdx.x * blockDim.x + threadIdx.x; k < a.slot_stride / 4;
             k += stripes * blockDim.x)
            reinterpret_cast<float4*>(output)[k] = reinterpret_cast<const float4*>(input)[k];
    } else {
        sync_layer<false,true>(a,b,blockIdx.x-stripes,gridDim.x-stripes,input);
    }
}

constexpr bool store=false;

constexpr int stride=81920,offset=73728,slots=19,rows=16,keys=rows*1024,pos=256,layer=keys+2*pos;
using W=uint32_t;
void trial(int B,int varied,int axes,bool pin){
 Buf<W> state(slots*stride),working(slots*2),storage(11*layer/4),ids(B),ind(B);
 state.randomize();working.randomize();storage.randomize();
 Qwen4Sources map{};
 for(int i=0;i<B;i++){ids.cpu[i]=9+i;ind.cpu[i]=15-i;map.from[i]=varied==1?0:varied==2&&i%2?9+i:i;}
 ids.put();ind.put();
 auto raw=state.cpu,tokens=working.cpu,cache=storage.cpu;
 SyncArgs a{(float*)state.d,stride,offset,(int*)ids.d,(int*)ids.d,(int*)ind.d,(int*)working.d,
            (std::byte*)storage.d,layer,keys,pos,0,10,11,axes,true};
 int tail[2]={int(rng()%230000),varied==1?-1:int(rng()%230000)};
 int* v=tail;
 if(pin){CK(cudaMallocHost(&v,8));std::copy_n(tail,2,v);}
 for(int i=0;i<B;i++){
  int dst=ids.cpu[i],src=map.from[i],row=ind.cpu[i];
  W* to=raw.data()+dst*stride;
  if(!store)copy_n(state.cpu.data()+src*stride,stride,to);
  W* aux=to+offset;
  for(int j=0;j<2;j++){
   if(store)tokens[2*dst+j]=aux[j]=v[j];else tokens[2*dst+j]=aux[j];
  }
  for(int l=0;l<10;l++){
   W* t=cache.data()+layer/4*l;
   W* x=aux+64+256*l;W* y=t+256*row;
   if(store)copy_n(y,256,x);else copy_n(x,256,y);
   x=aux+64+256*11+3*l;
   W* p=t+keys/4+3*row;W* one=t+(keys+pos)/4+row;
   if(store){for(int j=0;j<3;j++)x[j]=axes==3?p[j]:*one;}
   else {copy_n(x,3,p);*one=x[0];}
  }
 }
 Jobs jobs;

 jobs={{"stock",[&]{
  for(int j=0;j<B;j++)if(ids.cpu[j]!=map.from[j])CK(cudaMemcpyAsync(state.d+ids.cpu[j]*stride,state.d+map.from[j]*stride,4*stride,cudaMemcpyDeviceToDevice,ST));
  state_sync_kernel<false,true><<<dim3(B,10),256,0,ST>>>(a);CK(cudaGetLastError());
 }},{"move",[&]{
  Qwen4Sources packed{};
  for(int j=0;j<B;j++){
   const int x=map.from[j],y=ids.cpu[j];
   packed.from[j]=x;
   for(int k=0;k<j;k++){EQ(y!=ids.cpu[k]&&x!=ids.cpu[k]&&y!=map.from[k],j);}
  }
  bring_histories<<<dim3(90,B),256,0,ST>>>(a,packed,80);CK(cudaGetLastError());
 }}};

 for(auto&job:jobs){
  state.put();working.put();storage.put();job.second();finish();
  auto verify=[&](auto& buf,const auto& expected){
    vector<W> result(expected.size());CK(cudaMemcpy(result.data(),buf.d,4*result.size(),cudaMemcpyDeviceToHost));EQ(expected==result,B);
  };
  verify(state,raw);verify(working,tokens);verify(storage,cache);
 }
 string op=store?(pin?"pinned":"host"):(B==1||B-(varied==2?B/2:0)<2?"control":"move");
 measure(op,to_string(B)+"_"+to_string(varied)+"_"+to_string(axes),jobs,60);
 if(pin)CK(cudaFreeHost(v));
}
int main(int argc,char**argv){
 start(argc,argv);
 if(store){for(bool pin:{false,true})for(int a:{1,3})for(int j=0;j<12;j++)trial(1,j,a,pin);}
 else for(int b=1;b<=8;b++)for(int j=0;j<3;j++)trial(b,j,3,false);
}
