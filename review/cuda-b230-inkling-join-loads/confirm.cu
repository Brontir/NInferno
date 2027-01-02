#include "bench.h"
#include <math_constants.h>
namespace inkl {
inline constexpr int kWarpSize          = 32;
inline constexpr unsigned kFullWarpMask = 0xffffffffu;

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(mask, x, offset, Width);
    }
    return x;
}

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_reduce_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x += __shfl_down_sync(mask, x, offset, Width);
    }
    return x;
}

template <int Width = kWarpSize>
__device__ __forceinline__ float warp_max(float x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(mask, x, offset, Width));
    }
    return x;
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
namespace detail{
inline constexpr int kGemma4PageTokensLog2 = 6; // kPagedKVPageSize = 64

struct Gemma4KvAddress {
    std::int32_t capacity        = 0; // rows of one head plane (a page pool: 64 * pages)
    std::int64_t image_elements  = 0; // slot storage: elements of one image, D * capacity * Hkv
    const std::int32_t* tables   = nullptr; // paged: I32 [pages_per_row, table rows]
    std::int32_t pages_per_row   = 0;
    const std::int32_t* bindings = nullptr; // per batch row: its table row or image; null: 0
    const std::int32_t* stored   = nullptr; // per batch row: tokens that write; null: all
};

#ifdef __CUDACC__
// The table row or image of batch row b.
__device__ __forceinline__ int gemma4_kv_binding(const Gemma4KvAddress& a, int b) {
    return a.bindings != nullptr ? a.bindings[b] : 0;
}

// Whether token j of batch row b writes its keys and values (Gemma4KvLayer::stored).
__device__ __forceinline__ bool gemma4_kv_stores(const Gemma4KvAddress& a, int b, int j) {
    return a.stored == nullptr || j < a.stored[b];
}

// Element offset of a binding's planes from the start of the layer's k (or v) tensor.
__device__ __forceinline__ std::int64_t gemma4_kv_plane_offset(const Gemma4KvAddress& a,
                                                               int binding) {
    return a.tables != nullptr ? 0 : static_cast<std::int64_t>(binding) * a.image_elements;
}

// The table row of a paged binding, or null for slot storage.
__device__ __forceinline__ const std::int32_t* gemma4_kv_table(const Gemma4KvAddress& a,
                                                               int binding) {
    return a.tables != nullptr ? a.tables + static_cast<std::int64_t>(binding) * a.pages_per_row
                               : nullptr;
}

// Pool row of absolute position p through one table row.
__device__ __forceinline__ int gemma4_kv_page_slot(const std::int32_t* table, int p) {
    return (table[p >> kGemma4PageTokensLog2] << kGemma4PageTokensLog2) +
           (p & ((1 << kGemma4PageTokensLog2) - 1));
}

// A row's scale sits at (element offset of the row) / D in the scale plane: the scale planes
// are the code planes without their D axis.

// Row of absolute position p inside one head plane of the binding.
__device__ __forceinline__ int gemma4_kv_slot(const Gemma4KvAddress& a, int binding, int p) {
    const std::int32_t* table = gemma4_kv_table(a, binding);
    return table != nullptr ? gemma4_kv_page_slot(table, p) : p % a.capacity;
}
#endif

}
namespace pdl {
__device__ __forceinline__ void trigger_dependents() {
#if __CUDA_ARCH__>=900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}
}
constexpr int kAttnWarps    = 4;
constexpr int kAttnMaxGroup = 4;  // query heads a KV head
constexpr int kAttnMaxSplit = 16; // key splits a (group, column)
// Columns a launch of the invariant profile, whose every column takes all the splits.
constexpr int kAttnInvariantColumns = 64;

struct AttnParams {
    const __nv_bfloat16 *q, *r, *sink, *k, *v;
    const float* bias;
    const std::int32_t* positions;
    __nv_bfloat16* out;
    float* part; // splits > 1: [column, Hq, split] partials of (m, z, acc[D])
    detail::Gemma4KvAddress kv;
    int q_heads, kv_heads, d, dr, extent, window, tokens, splits;
    int first; // the launch's first column
};

constexpr int kAttnPart = 2 + 128; // m, z, acc[128]

template <int S>
__global__ void attention_join_pairs_kernel(AttnParams p, const __nv_bfloat16* gate) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
    constexpr unsigned mask = 0xffffffffU;
    const int lane = threadIdx.x, col = p.first + blockIdx.y;
    const std::int64_t qh = static_cast<std::int64_t>(col) * p.q_heads + blockIdx.x;
    const float* part     = p.part + qh * p.splits * kAttnPart;
    const float sink      = __bfloat162float(p.sink[qh]);
    static_assert(kAttnPart % 2 == 0 && S <= 32);
    float ms = -INFINITY, zs = 0.0F;
    if (lane < S) {
        ms = part[lane * kAttnPart];
        zs = part[lane * kAttnPart + 1];
    }
    float mt = sink;
#pragma unroll
    for (int s = 0; s < S; ++s) mt = fmaxf(mt, __shfl_sync(mask, ms, s));
    const float w = ms == -INFINITY ? 0.0F : expf(ms - mt);
    float zt      = expf(sink - mt);
    float2 acc[2]{};
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const float c   = __shfl_sync(mask, w, s);
        zt              = __fmaf_rn(__shfl_sync(mask, zs, s), c, zt);
        const auto* row = reinterpret_cast<const float2*>(part + s * kAttnPart + 2);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float2 v = row[lane + 32 * j];
            acc[j].x       = __fmaf_rn(v.x, c, acc[j].x);
            acc[j].y       = __fmaf_rn(v.y, c, acc[j].y);
        }
    }
    auto* out         = reinterpret_cast<__nv_bfloat162*>(p.out + qh * p.d);
    const auto* gates = reinterpret_cast<const __nv_bfloat162*>(gate + qh * p.d);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i    = lane + 32 * j;
        const float2 g = __bfloat1622float2(gates[i]);
        const float2 y = __bfloat1622float2(__floats2bfloat162_rn(acc[j].x / zt, acc[j].y / zt));
        out[i]         = __floats2bfloat162_rn(y.x * sigmoid(g.x), y.y * sigmoid(g.y));
    }
}
namespace next{
template <int S>
__global__ void attention_join_pairs_kernel(AttnParams p, const __nv_bfloat16* gate) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
    constexpr unsigned mask = 0xffffffffU;
    const int lane = threadIdx.x, col = p.first + blockIdx.y;
    const std::int64_t qh = static_cast<std::int64_t>(col) * p.q_heads + blockIdx.x;
    const float* part     = p.part + qh * S * kAttnPart;
    const float sink      = __bfloat162float(p.sink[qh]);
    static_assert(kAttnPart % 2 == 0 && S <= 32);
    // D=128 and the split stride of 130 floats both preserve
    // pair alignment. Start the gate and partial reads together.
    const auto* gates  = reinterpret_cast<const __nv_bfloat162*>(gate + qh * 128);
    const float2 stats = lane < S ? *reinterpret_cast<const float2*>(part + lane * kAttnPart)
                                  : make_float2(-INFINITY, 0.f);
    const float ms = stats.x, zs = stats.y;
    float2 g[2], x[S][2];
#pragma unroll
    for (int j = 0; j < 2; ++j) g[j] = __bfloat1622float2(gates[lane + 32 * j]);
#pragma unroll
    for (int i = 0; i < S; ++i) {
        const auto* row = reinterpret_cast<const float2*>(part + i * kAttnPart + 2);
#pragma unroll
        for (int j = 0; j < 2; ++j) x[i][j] = row[lane + 32 * j];
    }
    float mt = sink;
#pragma unroll
    for (int s = 0; s < S; ++s) mt = fmaxf(mt, __shfl_sync(mask, ms, s));
    const float w = ms == -INFINITY ? 0.0F : expf(ms - mt);
    float zt      = expf(sink - mt);
    float2 acc[2]{};
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const float c   = __shfl_sync(mask, w, s);
        zt              = __fmaf_rn(__shfl_sync(mask, zs, s), c, zt);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float2 v = x[s][j];
            acc[j].x       = __fmaf_rn(v.x, c, acc[j].x);
            acc[j].y       = __fmaf_rn(v.y, c, acc[j].y);
        }
    }
    auto* out = reinterpret_cast<__nv_bfloat162*>(p.out + qh * 128);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i    = lane + 32 * j;
        const float2 y = __bfloat1622float2(__floats2bfloat162_rn(acc[j].x / zt, acc[j].y / zt));
        out[i]         = __floats2bfloat162_rn(y.x * sigmoid(g[j].x), y.y * sigmoid(g[j].y));
    }
}
}
template<int S>void trial(int T, int H, int first){
 const int rows=T*H,all=rows+first*H;
 Buf<float> part(all*S*130);
 Buf<B> o(all*128),g(o.n),sink(all);
 auto s0=vals<B>(all,2.f),ga=vals<B>(o.n,5.f);g.up(ga);sink.up(s0);
 auto p0=vals<float>(part.n,.25f);
 for(int i=0;i<all;i++)for(int j=0;j<S;j++){
    float* src=p0.data()+130*(i*S+j);
    if((i%17==6 && j>=S/2)||i%29==5){src[0]=-INFINITY;src[1]=0.f;}
    else {src[0]*=7;src[1]+=1;}
 }
 part.up(p0);
 AttnParams a{};a.q_heads=H;a.splits=S;a.d=128;a.part=part.p;a.out=o.p;a.first=first;a.sink=sink.p;
 auto launch=[&](bool cand){
   auto fn=cand?next::attention_join_pairs_kernel<S>:attention_join_pairs_kernel<S>;
   fn<<<dim3(H,T),32,0,s>>>(a,g.p);
 };
 std::vector<B> gold;
 check(launch,[&](bool candidate){
  auto y=o.get();
  if(!candidate)gold=y;else compare(y,gold);
  o.reset();
 });
 auto zeros=blank<B>(first*H*128);
 VALID(!first||!memcmp(gold.data(),zeros.data(),zeros.size()*sizeof(B)));
 for(int i=first*H;i<all;i++){
    double den=std::exp(double(float(s0[i]))),num[128]{};
    for(int j=0;j<S;j++){
       float* src=p0.data()+130*(i*S+j);double w=std::exp(double(src[0]));
       den+=w*src[1];for(int d=0;d<128;d++)num[d]+=w*src[2+d];
    }
    for(int d=0;d<128;d++){
       double want=(num[d]/den)/(1.+std::exp(-double(float(ga[i*128+d]))));
       VALID(std::abs(want-float(gold[i*128+d]))<=.009*std::abs(want)+.000001);
    }
 }
 bench("r5f",T,1,H,S,first,30,launch);
}
template<int S>void sweep(){
 for(int T:{1,2,5,7,9,13,19,31,53}){
    for(int H:{12,24,32}){
      if(S<16&&T>8&&((T/2-1)*H/3*S>2*sms || T*H/3*S<sms))continue;
      trial<S>(T,H,0);
    }
 }
 if constexpr(S==16)trial<S>(7,24,64);
}
void run(){
 []<int...I>(std::integer_sequence<int,I...>){
  (sweep<I+2>(),...);
 }(std::make_integer_sequence<int,15>{});
}
}



int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");inkl::run();CK(cudaStreamDestroy(s));return 0;}
