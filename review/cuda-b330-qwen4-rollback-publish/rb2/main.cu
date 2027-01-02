#include "tim.cuh"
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
__global__ void state_sync_kernel(SyncArgs a) {
    const int b    = blockIdx.x;
    const int slot = a.slots[b];
    const int row  = a.rows[b];
    if (slot < 0 || row < 0) { return; }
    auto* aux =
        reinterpret_cast<std::byte*>(a.plane + std::int64_t(slot) * a.slot_stride + a.aux_offset);
    auto* aux_tokens = reinterpret_cast<std::int32_t*>(aux);
    if (a.tokens_too && (!Split || blockIdx.y == 0) && threadIdx.x < 2) {
        if constexpr (Store) {
            aux_tokens[threadIdx.x] = a.tokens[2 * a.token_slots[b] + threadIdx.x];
        } else {
            a.tokens[2 * a.token_slots[b] + threadIdx.x] = aux_tokens[threadIdx.x];
        }
    }
    auto* aux_pos = reinterpret_cast<std::int32_t*>(aux + kAuxKeys + kTailKeyB * a.bound_layers);
    for (int l = a.layer_begin + (Split ? blockIdx.y : 0); l < a.layer_end;
         l += Split ? gridDim.y : 1) {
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
__global__ void return_slots_kernel(const float* kept, const std::int32_t* destination, float* conv,
                                    std::int64_t conv_stride) {
    const int b      = blockIdx.y;
    const auto* from = reinterpret_cast<const float4*>(kept + b * conv_stride);
    auto* to         = reinterpret_cast<float4*>(conv + destination[b] * conv_stride);
    for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < conv_stride / 4;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        to[i] = from[i];
    }
}

template <bool Store, bool Split>
__device__ __forceinline__ void sync_layer(SyncArgs a, int b, int part, int step, float* saved = nullptr) {
    const int slot = a.slots[b];
    const int row  = a.rows[b];
    if (slot < 0 || row < 0) { return; }
    auto* aux =
        reinterpret_cast<std::byte*>((saved ? saved : a.plane + std::int64_t(slot) * a.slot_stride) + a.aux_offset);
    auto* aux_tokens = reinterpret_cast<std::int32_t*>(aux);
    if (a.tokens_too && (!Split || part == 0) && threadIdx.x < 2) {
        if constexpr (Store) {
            aux_tokens[threadIdx.x] = a.tokens[2 * a.token_slots[b] + threadIdx.x];
        } else {
            a.tokens[2 * a.token_slots[b] + threadIdx.x] = aux_tokens[threadIdx.x];
        }
    }
    auto* aux_pos = reinterpret_cast<std::int32_t*>(aux + kAuxKeys + kTailKeyB * a.bound_layers);
    for (int l = a.layer_begin + (Split ? part : 0); l < a.layer_end;
         l += Split ? step : 1) {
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

__global__ void restore_parallel(SyncArgs a,float* kept,int stripes) {
    const int b=blockIdx.y;
    auto* saved=kept+std::int64_t(b)*a.slot_stride;
    if(blockIdx.x>=stripes){
    sync_layer<false,true>(a,b,blockIdx.x-stripes,gridDim.x-stripes,saved);
        return;
    }
    const auto* from = reinterpret_cast<const float4*>(saved);
    auto* to         = reinterpret_cast<float4*>(a.plane + a.slots[b]*a.slot_stride);
    for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < a.slot_stride / 4;
         i += std::int64_t(stripes) * blockDim.x) {
        to[i] = from[i];
    }
}
__global__ void restore_together(SyncArgs a,float* kept,int stripes) {
    const int b=blockIdx.y;
    auto* saved=kept+std::int64_t(b)*a.slot_stride;
    const auto* from = reinterpret_cast<const float4*>(saved);
    auto* to         = reinterpret_cast<float4*>(a.plane + a.slots[b]*a.slot_stride);
    for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < a.slot_stride / 4;
         i += std::int64_t(stripes) * blockDim.x) {
        to[i] = from[i];
    }
    sync_layer<false,true>(a,b,blockIdx.x,gridDim.x,saved);
}

void run(int H,int B,int L,int skip){
 const int C=4*H, stride=C*10;
 int layers=L+1,rows=B+3;
 if(256+1036*layers>4*C)return;
 size_t key=1024*rows,pos=((12*rows+255)/256)*256,layer=key+pos+256;
 Buf<float> plane((B+2)*stride), kept(B*stride);
 Buf<int> tokens((B+2)*2),slots(B),ids(B);
 Buf<unsigned char> tails(layer*layers+128);
 plane.randomize();kept.randomize();tokens.randomize();tails.randomize();
 for(int i=0;i<B;i++){slots.cpu[i]=B-i;ids.cpu[i]=skip&&i%3==0?-1:i+2;}
 slots.put();ids.put();
 SyncArgs a{plane.d,stride,9*C,slots.d,slots.d,ids.d,tokens.d,(std::byte*)tails.d,layer,key,pos,0,L,layers,1,true};
 auto initial=plane.cpu,expected=plane.cpu;
 auto it=tokens.cpu,et=tokens.cpu;
 auto ix=tails.cpu,ex=tails.cpu;
 for(int i=0;i<B;i++){
    int d=slots.cpu[i],r=ids.cpu[i];
    memcpy(expected.data()+size_t(d)*stride,kept.cpu.data()+size_t(i)*stride,4*stride);
    if(r<0)continue;
    auto aux=(unsigned char*)(kept.cpu.data()+size_t(i)*stride+9*C);
    memcpy(et.data()+2*d,aux,8);
    for(int l=0;l<L;l++){
        auto t=ex.data()+layer*l;
        memcpy(t+1024*r,aux+256+1024*l,1024);
        memcpy(t+key+12*r,aux+256+1024*layers+12*l,12);
        memcpy(t+key+pos+4*r,aux+256+1024*layers+12*l,4);
    }
 }
 auto reset=[&]{plane.cpu=initial;plane.put();tokens.cpu=it;tokens.put();tails.cpu=ix;tails.put();};
 auto oracle=[&]{
  plane.get();tokens.get();tails.get();
  EQ(!memcmp(plane.cpu.data(),expected.data(),expected.size()*4),H);
  EQ(tokens.cpu==et,L);EQ(tails.cpu==ex,L);
 };
 int sms; CK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0));
 int stripes=16*B<sms*2?(stride+1023)/1024:16;
 Jobs j={{"stock",[&]{
    return_slots_kernel<<<dim3(stripes,B),256,0,ST>>>(kept.d,slots.d,plane.d,stride);
    if(L>1)state_sync_kernel<false,true><<<dim3(B,L),256,0,ST>>>(a);
    else state_sync_kernel<false,false><<<B,256,0,ST>>>(a);
 }}};
 j.push_back({"parallel",[&]{restore_parallel<<<dim3(stripes+max(1,L),B),256,0,ST>>>(a,kept.d,stripes);}});
 j.push_back({"together",[&]{restore_together<<<dim3(stripes,B),256,0,ST>>>(a,kept.d,stripes);}});

 bench("rollback",to_string(H)+"-"+to_string(B)+"-"+to_string(L)+"-"+to_string(skip),j,reset,oracle);
}
int main(int argc,char**argv){
 start(argc,argv);
for(int h:{2048,2560})for(int b:{1,2,4,8})for(int l:{0,1,8,16,24,30,32})for(int skip:{0,1})run(h,b,l,skip);}
