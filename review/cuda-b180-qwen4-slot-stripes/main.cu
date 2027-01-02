#include "tim.cuh"
#include <cstddef>
namespace ops {constexpr float kQwen4HcHalfUnit=16.0F;}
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

template <bool Rows>
__global__ void gdn_gating_kernel(const __nv_bfloat16* ba, const float* a_log, const float* dt_bias,
                                  float* g, float* beta, int heads, int tokens) {
    int h, t, i;
    if constexpr (Rows) {
        h = threadIdx.x;
        t = blockIdx.x * blockDim.y + threadIdx.y;
        if (t >= tokens) { return; }
        i = t * heads + h;
    } else {
        i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= heads * tokens) { return; }
        h = i % heads;
        t = i / heads;
    }
    const float b        = __bfloat162float(ba[t * 2 * heads + h]);
    const float a        = __bfloat162float(ba[t * 2 * heads + heads + h]) + dt_bias[h];
    const float softplus = a > 20.0F ? a : log1pf(expf(a));
    g[i]                 = -expf(a_log[h]) * softplus;
    beta[i]              = 1.0F / (1.0F + expf(-b));
}

// `kept` (or null): row b's source slot goes there too.
__global__ void move_slots_kernel(const std::int32_t* source, const std::int32_t* destination,
                                  float* conv, std::int64_t conv_stride, std::int32_t* tokens,
                                  float* kept) {
    const int b      = blockIdx.y;
    const int s      = source[b];
    const int d      = destination[b];
    const bool moves = s != d;
    if (!moves && kept == nullptr) { return; }
    const auto* from = reinterpret_cast<const float4*>(conv + s * conv_stride);
    auto* to         = reinterpret_cast<float4*>(conv + d * conv_stride);
    auto* copy = kept == nullptr ? nullptr : reinterpret_cast<float4*>(kept + b * conv_stride);
    for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < conv_stride / 4;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        const float4 v = from[i];
        if (moves) { to[i] = v; }
        if (copy != nullptr) { copy[i] = v; }
    }
    if (moves && blockIdx.x == 0 && threadIdx.x < 2) {
        tokens[2 * d + threadIdx.x] = tokens[2 * s + threadIdx.x];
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

__global__ void advance_tokens_kernel(const std::int32_t* tokens, int rows, int sequences,
                                      const std::int32_t* slots, std::int32_t* history) {
    const int b = threadIdx.x;
    if (b >= sequences) { return; }
    std::int32_t* h         = history + 2 * slots[b];
    const std::int32_t last = tokens[rows * b + rows - 1];
    const std::int32_t prev = rows >= 2 ? tokens[rows * b + rows - 2] : h[0];
    h[0]                    = last;
    h[1]                    = prev;
}

// Of FP32 values, or of FP16 ones (ops::kQwen4HcHalfUnit).
template <class Four>
__global__ void residual_bf16_kernel(const Four* in, __nv_bfloat162* out, std::int64_t quads) {
    for (std::int64_t i = blockIdx.x * std::int64_t(blockDim.x) + threadIdx.x; i < quads;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        float4 v;
        if constexpr (std::is_same_v<Four, float4>) {
            v = in[i];
        } else {
            constexpr float unit = ops::kQwen4HcHalfUnit;
            const uint2 two      = in[i];
            const float2 a       = __half22float2(*reinterpret_cast<const __half2*>(&two.x));
            const float2 b       = __half22float2(*reinterpret_cast<const __half2*>(&two.y));
            v                    = make_float4(a.x * unit, a.y * unit, b.x * unit, b.y * unit);
        }
        out[2 * i]     = __floats2bfloat162_rn(v.x, v.y);
        out[2 * i + 1] = __floats2bfloat162_rn(v.z, v.w);
    }
}


template <bool Store, bool Split>
__global__ void sync_packets(SyncArgs a) {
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
        auto* keys       = reinterpret_cast<uint4*>(layer + std::size_t(row) * kTailKeyB);
        auto* aux_keys   = reinterpret_cast<uint4*>(aux + kAuxKeys + kTailKeyB * l);
        for (int i = threadIdx.x; i < int(kTailKeyB / 16); i += blockDim.x) {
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

template <class Four>
__global__ void residual_packet_kernel(const Four* in, __nv_bfloat162* out, std::int64_t quads) {
    for (std::int64_t i = blockIdx.x * std::int64_t(blockDim.x) + threadIdx.x; i < quads;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        float4 v;
        if constexpr (std::is_same_v<Four, float4>) {
            v = in[i];
        } else {
            constexpr float unit = ops::kQwen4HcHalfUnit;
            const uint2 two      = in[i];
            const float2 a       = __half22float2(*reinterpret_cast<const __half2*>(&two.x));
            const float2 b       = __half22float2(*reinterpret_cast<const __half2*>(&two.y));
            v                    = make_float4(a.x * unit, a.y * unit, b.x * unit, b.y * unit);
        }
        const auto a = __floats2bfloat162_rn(v.x, v.y);
        const auto b = __floats2bfloat162_rn(v.z, v.w);
        reinterpret_cast<uint2*>(out)[i] = make_uint2(*reinterpret_cast<const unsigned*>(&a),*reinterpret_cast<const unsigned*>(&b));
    }
}


template<class T> void compare(Buf<T>& b,vector<T>& ref){
 b.get(); if(ref.empty()){ref=b.cpu;return;}
 if(memcmp(ref.data(),b.cpu.data(),ref.size()*sizeof(T))) {
   for(size_t i=0;i<ref.size();++i) if(memcmp(&ref[i],&b.cpu[i],sizeof(T))) {fprintf(stderr,"first diff %lld\n",(long long)i);exit(3);}
 }
}

int sm;
void move(int B,int A,int keep,int self){
 int slots=B*2+2;
 Buf<int> src(B),dst(B),tokens(2*slots);Buf<float> r(slots*A+32),copy(B*A+32);
 r.randomize();tokens.randomize();copy.randomize();auto pp=r.cpu;auto tt=tokens.cpu;auto cp=copy.cpu;
 for(int i=0;i<B;i++){src.cpu[i]=i;dst.cpu[i]=self&&i%2==0?i:slots-1-i;}
 src.put();dst.put();
 Jobs fs;
 auto add=[&](string name,int b,int g){fs.push_back({name,[&,b,g]{
   if(keep<2)move_slots_kernel<<<dim3(g,B),b,0,ST>>>(src.d,dst.d,r.d,A,tokens.d,keep?copy.d:nullptr);
   else return_slots_kernel<<<dim3(g,B),b,0,ST>>>(copy.d,dst.d,r.d,A);
 }});};
 add("stock",256,16);bool spread = 16*B < 2*sm && A>16384 && A<=67108864;
 add(spread?"full":"same",256,spread?(A+1023)/1024:16);
 auto fr=pp;auto fc=cp;auto ft=tt;
 for(int i=0;i<B;i++){
   auto srcslot=src.cpu[i],dstslot=dst.cpu[i];
   if(keep<2){
    memcpy(fr.data()+dstslot*A,pp.data()+srcslot*A,4*A);
    memcpy(ft.data()+2*dstslot,tt.data()+2*srcslot,8);
    if(keep)memcpy(fc.data()+i*A,pp.data()+srcslot*A,4*A);
   } else memcpy(fr.data()+dstslot*A,cp.data()+i*A,4*A);
 }
 bench("move",to_string(B)+"-"+to_string(A)+"-"+to_string(keep)+"-"+to_string(self),fs,[&]{
  r.cpu=pp;tokens.cpu=tt;copy.cpu=cp;r.put();tokens.put();copy.put();
 },[&]{compare(r,fr);compare(copy,fc);compare(tokens,ft);},B<=4?14:4,3);
}
int main(int argc,char**argv){
 start(argc,argv);CK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,0));
 for(int b:{1,2,3,4,5,8,12,16,24})for(int a:{16384,81920,81924,102400,122880})for(int k:{0,1,2})for(int i=0;i<(k==2?1:2);i++)move(b,a,k,i);
 finish();
}
