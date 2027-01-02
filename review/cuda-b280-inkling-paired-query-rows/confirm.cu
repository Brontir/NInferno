#include "bench.h"
namespace ink {
constexpr int kInkling2MaxMixStates=12,kInkling2MaxMixQueries=4;
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffffU, v, o); }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, o)); }
    return v;
}

// Sum over a block of blockDim.x (a multiple of 32, <= 1024) threads; every thread gets it.
__device__ float block_sum(float v, float* scratch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) { scratch[warp] = v; }
    __syncthreads();
    float total = 0;
    for (int w = 0; w < warps; ++w) { total += scratch[w]; }
    return total;
}

__device__ __forceinline__ float bf(const __nv_bfloat16* p, std::int64_t i) {
    return __bfloat162float(p[i]);
}

struct MixParams {
    const __nv_bfloat16* states[kInkling2MaxMixStates];
    __nv_bfloat16* out[kInkling2MaxMixQueries];
    const float* query;
    int count, queries, hidden;
};

constexpr int kMixThreads = 256;
constexpr int kMixSums    = kInkling2MaxMixStates * (kInkling2MaxMixQueries + 1);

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
struct PrepareCache {
    __nv_bfloat16 *key, *value;
    detail::Gemma4KvAddress kv;
    int tokens;
};

struct PrepareParams {
    __nv_bfloat16 *q, *k, *v, *r;
    const float *q_clip, *rel_clip;
    const std::int32_t* positions;
    int q_heads, kv_heads, d, dr;
    float qk_clip, rel_clip_value, eps, alpha, floor;
    bool full;
};

// Keep the narrow prepare kernel's original argument and generated code.
struct StripeParams : PrepareParams {
    PrepareCache cache;
};

namespace master{
// Four full warp stripes in each Q, K and V row. R uses the same
// 32-lane reduction tree with zeroes in the high half.
// Keep the full-layer scale a compile-time no-op in the static filter.
// Mutating a larger argument in the block made a per-thread copy on SM120.
template <bool Sliding = false>
__device__ __forceinline__ void prepare_stripe(const StripeParams& p, int row, int t,
                                               const float* filtered = nullptr, int owner = -1) {
    const int lane = threadIdx.x & 31;
    const int hq = p.q_heads, hkv = p.kv_heads;
    if (row >= 2 * hq + 2 * hkv) { return; }
    const auto tau = [&] {
        if (Sliding || !p.full) { return 1.0F; }
        const float pos = static_cast<float>(p.positions[t]) + 1.0F;
        return 1.0F + p.alpha * logf(fmaxf(1.0F, pos / p.floor));
    };
    if (row >= hq + 2 * hkv) {
        const int h    = row - hq - 2 * hkv;
        auto* x        = p.r + (static_cast<std::int64_t>(t) * hq + h) * 16;
        const float z  = lane < 16 ? __bfloat162float(x[lane]) *
                                        p.rel_clip[static_cast<std::int64_t>(h) * 16 + lane]
                                   : 0.0F;
        const float sq = warp_sum(z * z);
        const float f  = p.rel_clip_value / fmaxf(sqrtf(sq), p.rel_clip_value) * tau();
        if (lane < 16) { x[lane] = __float2bfloat16(z * f); }
        return;
    }
    const bool q   = row < hq;
    const bool v   = row >= hq + hkv;
    const int head = q ? row : row - hq - (v ? hkv : 0);
    const auto at  = static_cast<std::int64_t>(t) * (q ? hq : hkv) + head;
    auto* x        = (q ? p.q : v ? p.v : p.k) + at * 128;
    __nv_bfloat16* dst = nullptr;
    if (!q && p.cache.key) {
        const auto& a = p.cache.kv;
        // The filter CTA already owns one sequence. The separate preparation
        // grid numbers its columns across all sequences.
        const int s   = Sliding ? owner : t / p.cache.tokens;
        const int off = t - s * p.cache.tokens;
        if (detail::gemma4_kv_stores(a, s, off)) {
            const int binding = detail::gemma4_kv_binding(a, s);
            const int slot    = detail::gemma4_kv_slot(a, binding, p.positions[t]);
            dst = (v ? p.cache.value : p.cache.key) + detail::gemma4_kv_plane_offset(a, binding) +
                  (static_cast<std::int64_t>(head) * a.capacity + slot) * 128;
        }
    }
    float values[4], sq = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i       = lane + 32 * j;
        const float value = (filtered ? filtered[i] : __bfloat162float(x[i])) *
                            (q ? p.q_clip[static_cast<std::int64_t>(head) * 128 + i] : 1.0F);
        values[j] = value;
        sq += value * value;
    }
    sq = warp_sum(sq);
    const float f =
        v ? rsqrtf(sq / 128 + p.eps) : p.qk_clip / fmaxf(sqrtf(sq), p.qk_clip) * (q ? tau() : 1.0F);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const auto z     = __float2bfloat16(values[j] * f);
        x[lane + 32 * j] = z;
        if (dst) dst[lane + 32 * j] = z;
    }
}

// Keep the original argument list for wider grids and the observer path.
// The empty destination compiles away all cache address work.
__global__ void prepare_stripes_kernel(PrepareParams p) {
    prepare_stripe(StripeParams{p, {}}, blockIdx.x * 4 + (threadIdx.x >> 5), blockIdx.y);
}

__global__ void prepare_append_kernel(const __grid_constant__ StripeParams p) {
    prepare_stripe(p, blockIdx.x * 4 + (threadIdx.x >> 5), blockIdx.y);
}

// After the filters there is no other reader of these K and V columns.
// Skip suppressed rows before resolving a binding, exactly as the separate append.
__device__ __forceinline__ void prepare_kv_only(const StripeParams& p, int row, int t) {
    const int h = row - p.q_heads;
    if (h >= 2 * p.kv_heads) return;
    const auto& a      = p.cache.kv;
    const int sequence = t / p.cache.tokens;
    if (!detail::gemma4_kv_stores(a, sequence, t - sequence * p.cache.tokens)) return;
    const int binding = detail::gemma4_kv_binding(a, sequence);
    const int slot    = detail::gemma4_kv_slot(a, binding, p.positions[t]);
    const bool value  = h >= p.kv_heads;
    const int head    = h - (value ? p.kv_heads : 0);
    const auto* x     = (value ? p.v : p.k) + (std::int64_t(t) * p.kv_heads + head) * 128;
    auto* out = (value ? p.cache.value : p.cache.key) + detail::gemma4_kv_plane_offset(a, binding) +
                (std::int64_t(head) * a.capacity + slot) * 128;
    const int lane = threadIdx.x & 31;
    float values[4], sq = 0.0F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        values[j] = __bfloat162float(x[lane + 32 * j]);
        sq += values[j] * values[j];
    }
    sq            = warp_sum(sq);
    const float f = value ? rsqrtf(sq / 128 + p.eps) : p.qk_clip / fmaxf(sqrtf(sq), p.qk_clip);
#pragma unroll
    for (int j = 0; j < 4; ++j) out[lane + 32 * j] = __float2bfloat16(values[j] * f);
}

__global__ void prepare_to_cache_kernel(const __grid_constant__ StripeParams p) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int t   = blockIdx.y;
    if (row >= p.q_heads) {
        prepare_kv_only(p, row, t);
        return;
    }
    const int lane = threadIdx.x & 31;
    const auto at  = static_cast<std::int64_t>(t) * p.q_heads + row;
    auto* const q  = p.q + at * 128;
    auto* const r  = p.r + at * 16;
    float values[4], sq = 0.0F;
    // A query and its relative row use the same head and full-layer scale.
    // Keep the relative reduction's upper lanes at zero as in prepare_stripe.
    const float z = lane < 16 ? __bfloat162float(r[lane]) *
                                    p.rel_clip[static_cast<std::int64_t>(row) * 16 + lane]
                              : 0.0F;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int i   = lane + 32 * j;
        const float u = __bfloat162float(q[i]) * p.q_clip[static_cast<std::int64_t>(row) * 128 + i];
        values[j]     = u;
        sq += u * u;
    }
    const float rr = warp_sum(z * z);
    sq             = warp_sum(sq);
    float tau      = 1.0F;
    if (p.full) {
        const float pos = static_cast<float>(p.positions[t]) + 1.0F;
        tau             = 1.0F + p.alpha * logf(fmaxf(1.0F, pos / p.floor));
    }
    const float qr = p.qk_clip / fmaxf(sqrtf(sq), p.qk_clip) * tau;
    const float f  = p.rel_clip_value / fmaxf(sqrtf(rr), p.rel_clip_value) * tau;
    if (lane < 16) r[lane] = __float2bfloat16(z * f);
#pragma unroll
    for (int j = 0; j < 4; j++) q[lane + 32 * j] = __float2bfloat16(values[j] * qr);
}

}
namespace u10f{
// Four full warp stripes in each Q, K and V row. R uses the same
// 32-lane reduction tree with zeroes in the high half.
// Keep the full-layer scale a compile-time no-op in the static filter.
// Mutating a larger argument in the block made a per-thread copy on SM120.
template <bool Sliding = false>
__device__ __forceinline__ void prepare_stripe(const StripeParams& p, int row, int t,
                                               const float* filtered = nullptr, int owner = -1) {
    const int lane = threadIdx.x & 31;
    const int hq = p.q_heads, hkv = p.kv_heads;
    if (row >= 2 * hq + 2 * hkv) { return; }
    const auto tau = [&] {
        if (Sliding || !p.full) { return 1.0F; }
        const float pos = static_cast<float>(p.positions[t]) + 1.0F;
        return 1.0F + p.alpha * logf(fmaxf(1.0F, pos / p.floor));
    };
    if (row >= hq + 2 * hkv) {
        const int h    = row - hq - 2 * hkv;
        auto* x        = p.r + (static_cast<std::int64_t>(t) * hq + h) * 16;
        const float z  = lane < 16 ? __bfloat162float(x[lane]) *
                                        p.rel_clip[static_cast<std::int64_t>(h) * 16 + lane]
                                   : 0.0F;
        const float sq = warp_sum(z * z);
        const float f  = p.rel_clip_value / fmaxf(sqrtf(sq), p.rel_clip_value) * tau();
        if (lane < 16) { x[lane] = __float2bfloat16(z * f); }
        return;
    }
    const bool q   = row < hq;
    const bool v   = row >= hq + hkv;
    const int head = q ? row : row - hq - (v ? hkv : 0);
    const auto at  = static_cast<std::int64_t>(t) * (q ? hq : hkv) + head;
    auto* x        = (q ? p.q : v ? p.v : p.k) + at * 128;
    __nv_bfloat16* dst = nullptr;
    if (!q && p.cache.key) {
        const auto& a = p.cache.kv;
        // The filter CTA already owns one sequence. The separate preparation
        // grid numbers its columns across all sequences.
        const int s   = Sliding ? owner : t / p.cache.tokens;
        const int off = t - s * p.cache.tokens;
        if (detail::gemma4_kv_stores(a, s, off)) {
            const int binding = detail::gemma4_kv_binding(a, s);
            const int slot    = detail::gemma4_kv_slot(a, binding, p.positions[t]);
            dst = (v ? p.cache.value : p.cache.key) + detail::gemma4_kv_plane_offset(a, binding) +
                  (static_cast<std::int64_t>(head) * a.capacity + slot) * 128;
        }
    }
    float values[4], sq = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i       = lane + 32 * j;
        const float value = (filtered ? filtered[i] : __bfloat162float(x[i])) *
                            (q ? p.q_clip[static_cast<std::int64_t>(head) * 128 + i] : 1.0F);
        values[j] = value;
        sq += value * value;
    }
    sq = warp_sum(sq);
    const float f =
        v ? rsqrtf(sq / 128 + p.eps) : p.qk_clip / fmaxf(sqrtf(sq), p.qk_clip) * (q ? tau() : 1.0F);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const auto z     = __float2bfloat16(values[j] * f);
        x[lane + 32 * j] = z;
        if (dst) dst[lane + 32 * j] = z;
    }
}

// Keep the original argument list for wider grids and the observer path.
// The empty destination compiles away all cache address work.
__global__ void prepare_stripes_kernel(PrepareParams p) {
    prepare_stripe(StripeParams{p, {}}, blockIdx.x * 4 + (threadIdx.x >> 5), blockIdx.y);
}

__global__ void prepare_append_kernel(const __grid_constant__ StripeParams p) {
    prepare_stripe(p, blockIdx.x * 4 + (threadIdx.x >> 5), blockIdx.y);
}

// After the filters there is no other reader of these K and V columns.
// Skip suppressed rows before resolving a binding, exactly as the separate append.
__device__ __forceinline__ void prepare_kv_only(const StripeParams& p, int row, int t) {
    const int h = row - p.q_heads;
    if (h >= 2 * p.kv_heads) return;
    const auto& a      = p.cache.kv;
    const int sequence = t / p.cache.tokens;
    if (!detail::gemma4_kv_stores(a, sequence, t - sequence * p.cache.tokens)) return;
    const int binding = detail::gemma4_kv_binding(a, sequence);
    const int slot    = detail::gemma4_kv_slot(a, binding, p.positions[t]);
    const bool value  = h >= p.kv_heads;
    const int head    = h - (value ? p.kv_heads : 0);
    const auto* x     = (value ? p.v : p.k) + (std::int64_t(t) * p.kv_heads + head) * 128;
    auto* out = (value ? p.cache.value : p.cache.key) + detail::gemma4_kv_plane_offset(a, binding) +
                (std::int64_t(head) * a.capacity + slot) * 128;
    const int lane = threadIdx.x & 31;
    float values[4], sq = 0.0F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        values[j] = __bfloat162float(x[lane + 32 * j]);
        sq += values[j] * values[j];
    }
    sq            = warp_sum(sq);
    const float f = value ? rsqrtf(sq / 128 + p.eps) : p.qk_clip / fmaxf(sqrtf(sq), p.qk_clip);
#pragma unroll
    for (int j = 0; j < 4; ++j) out[lane + 32 * j] = __float2bfloat16(values[j] * f);
}

__global__ void prepare_two_queries_kernel(const __grid_constant__ StripeParams p) {
    const int t      = blockIdx.y;
    const int stripe = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (stripe >= p.q_heads / 2) {
        prepare_kv_only(p, stripe + p.q_heads / 2, t);
        return;
    }
    const int row = stripe * 2 + ((threadIdx.x >> 4) & 1), lane = threadIdx.x & 15;
    const auto at = static_cast<std::int64_t>(t) * p.q_heads + row;
    auto* const q = reinterpret_cast<__nv_bfloat162*>(p.q) + at * 64;
    auto* const r = p.r + at * 16;
    const auto* const gain =
        reinterpret_cast<const float2*>(p.q_clip) + static_cast<std::int64_t>(row) * 64;
    const float z =
        __bfloat162float(r[lane]) * p.rel_clip[static_cast<std::int64_t>(row) * 16 + lane];
    float rr = z * z;
    float2 x[4];
    float lo = 0, hi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c  = lane + 16 * i;
        const auto a = __bfloat1622float2(q[c]);
        const auto b = gain[c];
        x[i]         = make_float2(a.x * b.x, a.y * b.y);
        lo += x[i].x * x[i].x;
        hi += x[i].y * x[i].y;
    }
    // Scalar XOR 16,8,4,2 within each channel. Adjacent lanes
    // meet only after the four steps, at the scalar XOR 1.
#pragma unroll
    for (int j = 8; j; j >>= 1) {
        lo += __shfl_xor_sync(0xffffffffU, lo, j, 16);
        hi += __shfl_xor_sync(0xffffffffU, hi, j, 16);
        rr += __shfl_xor_sync(0xffffffffU, rr, j, 16);
    }
    float tau = 1.f;
    if (p.full) {
        const float pos = static_cast<float>(p.positions[t]) + 1.f;
        tau             = 1.f + p.alpha * logf(fmaxf(1.f, pos / p.floor));
    }
    const float qr = p.qk_clip / fmaxf(sqrtf(lo + hi), p.qk_clip) * tau;
    const float f  = p.rel_clip_value / fmaxf(sqrtf(rr), p.rel_clip_value) * tau;
    r[lane]        = __float2bfloat16(z * f);
#pragma unroll
    for (int i = 0; i < 4; ++i) q[lane + 16 * i] = __floats2bfloat162_rn(x[i].x * qr, x[i].y * qr);
}

__global__ void prepare_to_cache_kernel(const __grid_constant__ StripeParams p) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int t   = blockIdx.y;
    if (row >= p.q_heads) {
        prepare_kv_only(p, row, t);
        return;
    }
    const int lane = threadIdx.x & 31;
    const auto at  = static_cast<std::int64_t>(t) * p.q_heads + row;
    auto* const q  = p.q + at * 128;
    auto* const r  = p.r + at * 16;
    float values[4], sq = 0.0F;
    // A query and its relative row use the same head and full-layer scale.
    // Keep the relative reduction's upper lanes at zero as in prepare_stripe.
    const float z = lane < 16 ? __bfloat162float(r[lane]) *
                                    p.rel_clip[static_cast<std::int64_t>(row) * 16 + lane]
                              : 0.0F;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int i   = lane + 32 * j;
        const float u = __bfloat162float(q[i]) * p.q_clip[static_cast<std::int64_t>(row) * 128 + i];
        values[j]     = u;
        sq += u * u;
    }
    const float rr = warp_sum(z * z);
    sq             = warp_sum(sq);
    float tau      = 1.0F;
    if (p.full) {
        const float pos = static_cast<float>(p.positions[t]) + 1.0F;
        tau             = 1.0F + p.alpha * logf(fmaxf(1.0F, pos / p.floor));
    }
    const float qr = p.qk_clip / fmaxf(sqrtf(sq), p.qk_clip) * tau;
    const float f  = p.rel_clip_value / fmaxf(sqrtf(rr), p.rel_clip_value) * tau;
    if (lane < 16) r[lane] = __float2bfloat16(z * f);
#pragma unroll
    for (int j = 0; j < 4; j++) q[lane + 32 * j] = __float2bfloat16(values[j] * qr);
}

}
void trial(int T,int batch,int h,int hv,int layout,bool full,bool direct){
 const int cols=T*batch,d=128,dr=16;
 const int qN=cols*h*d,kN=cols*hv*d,rN=cols*h*dr;
 const int pages=(T+94+63)/64,cap=pages*64;
 const bool paged=layout==1;
 const int plane=batch*cap*hv*d;
 Buf<B> x(qN+2*kN+rN),cache(2*plane);
 Buf<float> weights((d+dr)*h);
 Buf<int> pos(cols),idx(batch),stored(batch),tab(batch*pages);
 auto w=vals<float>(weights.n,1.7f);
 auto seed=vals<B>(4093,1.5f);
 std::vector<B> input(x.n);
 for(size_t i=0;i<x.n;++i)input[i]=seed[i%seed.size()];
 std::vector<int> pp(cols),ii(batch),ss(batch),tt(tab.n);
 for(int t=0;t<cols;++t)pp[t]=(paged?63:cap-1)+t%T;
 for(int i=0;i<batch;++i){ii[i]=batch-i-1;ss[i]=!i?T:i==1?T/2:0;}
 for(int j=0;j<int(tt.size());++j)tt[j]=int(tt.size())-1-j;
 weights.up(w);x.up(input);pos.up(pp);idx.up(ii);tab.up(tt);stored.up(ss);
 StripeParams p{};
 p.q=x.p;p.k=x.p+qN;p.v=p.k+kN;p.r=p.v+kN;
 p.q_clip=weights.p;p.rel_clip=weights.p+d*h;p.positions=pos.p;
 p.q_heads=h;p.kv_heads=hv;p.d=d;p.dr=dr;
 p.qk_clip=3.0f;p.rel_clip_value=1.5f;p.eps=1e-6f;p.alpha=.17f;p.floor=51.f;p.full=full;
 if(layout!=2)p.cache={cache.p,cache.p+plane,{paged?cap*batch:cap,int64_t(cap)*hv*d,paged?tab.p:nullptr,pages,idx.p,stored.p},T};
 {
  const int mode=10;
  bool active=cols*h>=64*sms&&!(h%2);
  auto launch=[&](bool cand){
   const dim3 grid((h+hv*2+3)/4,cols);
   if(cand&&active)u10f::prepare_two_queries_kernel<<<dim3((h/2+hv*2+3)/4,cols),128,0,s>>>(p);
   else master::prepare_to_cache_kernel<<<grid,128,0,s>>>(p);
  };
  p.alpha=.17f;p.qk_clip=3.f;p.rel_clip_value=1.5f;
  weights.up(w);x.up(input);cache.reset();
  std::vector<B> expected,saved;
  check(launch,[&](bool cand){
    auto X=x.get(),Y=cache.get();
    if(cand){compare(X,expected);compare(Y,saved);}
    else {expected=X;saved=Y;}
    x.up(input);cache.reset();
  });
  for(int t=0;t<cols;t++){
   if(t>2&&t+1<cols&&t%T!=0&&t%T!=T-1&&t%T!=T/2&&t!=64)continue;
   const int b=t/T;
   double tau=full?1.+p.alpha*std::log(std::max(1.,(pp[t]+1.)/p.floor)):1.;
   for(int type=0;type<4;type++){
    int heads=type==0||type==3?h:hv,dim=type==3?dr:d;
    for(int j=0;j<heads;++j){
     int off=(type==0?0:qN+(type-1)*kN)+(t*heads+j)*dim;
     double z[128],sq=0;
     for(int i=0;i<dim;++i){
      double g=type==0?w[j*d+i]:type==3?w[h*d+j*dr+i]:1.;
      z[i]=g*float(input[off+i]);sq+=z[i]*z[i];
     }
     double limit=type==3?1.5:3.;
     double scale=type==2?1./std::sqrt(sq/d+1e-6):limit/std::max(limit,std::sqrt(sq))*(type==1?1.:tau);
     for(int i=0;i<dim;++i){
      double want=z[i]*scale;
      double tol=1e-5+.005*std::abs(want);
      bool kv=type==1||type==2;
      if(direct&&kv)VALID(float(expected[off+i])==float(input[off+i]));
      else VALID(std::abs(want-float(expected[off+i]))<tol);
      if(kv&&layout!=2){
       int row=paged?tt[ii[b]*pages+pp[t]/64]*64+pp[t]%64:pp[t]%cap;
       int at=(type-1)*plane+((paged?0:ii[b]*hv*cap)+j*p.cache.kv.capacity+row)*128+i;
       if(t%T<ss[b]) VALID(std::abs(want-float(saved[at]))<tol);
       else VALID(!memcmp(&saved[at],"ZZ",2));
      }
     }
    }
   }
  }
  // Stabilize repeated in-place rows without changing any compile-time decision.
  weights.up(std::vector<float>(weights.n,1.f));p.alpha=0;p.qk_clip=32.f;p.rel_clip_value=16.f;
  std::string tag="u10f";
  bench(tag.c_str(),T,batch,h,hv,layout+4*int(full)+8*int(active),cols>256?10:29,launch);
 }
}
void run(){
 for(int layout:{0,1})for(int full:{0,1})for(int H:{12,18,24,27})for(int batch:{1,2}){
  int point=(64*sms+H*batch-1)/(H*batch);
  std::vector<int> cases={131,177,273,427,512,725,993,1231,1678,point-3,point+4};
  std::sort(cases.begin(),cases.end());
  cases.erase(std::unique(cases.begin(),cases.end()),cases.end());
  for(int t:cases){
    if(t*batch<129||t*batch>2304)continue;
    if(H%2&&(full||t!=512))continue;
    trial(t,batch,H,H/3,layout,full,true);
  }
 }
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");ink::run();CK(cudaStreamDestroy(s));return 0;}
