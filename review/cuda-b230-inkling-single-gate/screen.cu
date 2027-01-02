#include "bench.h"
#ifndef NINFERNO_BUILD_ARCH
#if __CUDA_ARCH__ >=1200
#define NINFERNO_BUILD_ARCH 120
#else
#define NINFERNO_BUILD_ARCH 89
#endif
#endif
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

template <int Pairs>
struct alignas(Pairs* static_cast<int>(sizeof(__nv_bfloat162))) Bf16PairPack {
    static_assert(Pairs == 1 || Pairs == 2 || Pairs == 4);
    __nv_bfloat162 pair[Pairs];
};

using Bf16x4Pack = Bf16PairPack<2>;
using Bf16x8Pack = Bf16PairPack<4>;

template <class V, class T>
__device__ __forceinline__ V load_vec(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return *reinterpret_cast<const V*>(ptr);
}
template <class T, class V>
__device__ __forceinline__ void store_vec(T* ptr, V value) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    *reinterpret_cast<V*>(ptr) = value;
}
__device__ __forceinline__ __nv_bfloat162 sigmoid_gate_mul_pair(__nv_bfloat162 gate,
                                                                __nv_bfloat162 x) {
    const float r0 = __low2float(x) * sigmoid(__low2float(gate));
    const float r1 = __high2float(x) * sigmoid(__high2float(gate));
    return __floats2bfloat162_rn(r0, r1);
}
__launch_bounds__(256) __global__
    void sigmoid_gate_mul_bf16x8_kernel(const Bf16x8Pack* gate, Bf16x8Pack* x, std::int64_t packs) {
    // A programmatic dependent (the attention output projection at decode) may launch now: it
    // waits for this kernel before it reads, and streams its weights meanwhile.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < packs; i += stride) {
        const Bf16x8Pack gv = load_vec<Bf16x8Pack>(gate + i);
        Bf16x8Pack xv       = load_vec<Bf16x8Pack>(x + i);
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            xv.pair[pair] = sigmoid_gate_mul_pair(gv.pair[pair], xv.pair[pair]);
        }
        store_vec(x + i, xv);
    }
}
__device__ __forceinline__ void unpack_attn4(uint2 w, float (&x)[4]) {
    const __nv_bfloat162 a = reinterpret_cast<const __nv_bfloat162&>(w.x);
    const __nv_bfloat162 b = reinterpret_cast<const __nv_bfloat162&>(w.y);
    x[0] = __low2float(a), x[1] = __high2float(a), x[2] = __low2float(b), x[3] = __high2float(b);
}

__device__ __forceinline__ void load4(const __nv_bfloat16* row, int i, int d, float (&x)[4]) {
    if (i + 3 < d) {
        const uint2 w = *reinterpret_cast<const uint2*>(row + i);
        unpack_attn4(w, x);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) { x[j] = i + j < d ? __bfloat162float(row[i + j]) : 0.0F; }
    }
}

// Stage a whole pair in its BF16 representation. Adjacent keys normally need one
// table lookup or one remainder. A pair may straddle a page, a wrap or the last key.
struct AttnPair {
    uint2 k[2], v[2];
    float bias[2];
};

namespace master {
__device__ __forceinline__ AttnPair fetch_attn_pair(const AttnParams& p, int binding,
                                                    std::int64_t base, int key, int k1, int pos,
                                                    int lane) {
    AttnPair pair;
    const bool two  = key + 1 < k1;
    const int first = detail::gemma4_kv_slot(p.kv, binding, key);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int kk = u == 0 || two ? key + u : key;
        int slot     = first;
        if (u && two) {
            if (!p.kv.tables) {
                slot = first + 1 == p.kv.capacity ? 0 : first + 1;
            } else {
                constexpr int mask = (1 << detail::kGemma4PageTokensLog2) - 1;
                slot = (key & mask) == mask ? detail::gemma4_kv_slot(p.kv, binding, kk) : first + 1;
            }
        }
        const std::int64_t row = base + static_cast<std::int64_t>(slot) * 128 + 4 * lane;
        pair.k[u]              = *reinterpret_cast<const uint2*>(p.k + row);
        pair.v[u]              = *reinterpret_cast<const uint2*>(p.v + row);
        const int dist         = pos - kk;
        pair.bias[u]           = dist < p.extent && lane < p.dr
                                     ? p.bias[static_cast<std::int64_t>(dist) * p.dr + lane]
                                     : 0.0F;
    }
    return pair;
}

// The batch row's keys through its binding (kv_address.h: a ring image or a page table row). Lane
// l keeps dims 4l..4l+3 of every head of the group; each warp walks its split's keys two at a
// time; the block's warps then join, and either write the output (one split) or the partial.
template <int G, bool Wide = false>
__global__ void attention_kernel(AttnParams p) {
    const int D = Wide ? 128 : p.d;
    const int g = blockIdx.x, col = p.first + blockIdx.y, split = blockIdx.z,
              lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int b = col / p.tokens, h0 = g * G, i = 4 * lane;
    const int pos  = p.positions[col];
    const int low  = p.window ? max(0, pos - p.window + 1) : 0;
    const int n    = pos - low + 1;
    const int span = (n + p.splits - 1) / p.splits;
    const int k0 = low + split * span, k1 = min(pos + 1, k0 + span);
    // Keep the runtime rsqrt rounding, even for the full-width load path.
    const float sc          = rsqrtf(static_cast<float>(p.d));
    const int binding       = detail::gemma4_kv_binding(p.kv, b);
    const std::int64_t base = detail::gemma4_kv_plane_offset(p.kv, binding) +
                              static_cast<std::int64_t>(g) * p.kv.capacity * D;
    float qv[G][4], acc[G][4], rv[G], m[G], z[G];
#pragma unroll
    for (int hh = 0; hh < G; ++hh) {
        const std::int64_t qh = static_cast<std::int64_t>(col) * p.q_heads + h0 + hh;
        load4(p.q + qh * D, i, D, qv[hh]);
#pragma unroll
        for (int j = 0; j < 4; ++j) { qv[hh][j] *= sc, acc[hh][j] = 0.0F; }
        // The bias and the sink join the mask, after the scale (llama.cpp folds them into kq_mask).
        rv[hh] = lane < p.dr ? __bfloat162float(p.r[qh * p.dr + lane]) : 0.0F;
        m[hh] = -INFINITY, z[hh] = 0.0F;
    }
    // Three 128-channel query heads share each KV row in Inkling 2 Mini. Stage the next
    // pair while reducing this one. An odd tail loads its last valid row twice, as before.
    constexpr bool pipeline = Wide && G == 3;
    // On SM12x the extra shuffle pays for itself by avoiding one expf per head.
    constexpr bool split_weights = pipeline && NINFERNO_BUILD_ARCH / 10 == 12;
    int key                 = k0 + 2 * warp;
    AttnPair lead;
    if constexpr (pipeline) {
        if (key < k1) { lead = fetch_attn_pair(p, binding, base, key, k1, pos, lane); }
    }
    for (; key < k1; key += 2 * kAttnWarps) {
        const bool two = key + 1 < k1;
        float kx[2][4], vx[2][4], s[2][G];
        AttnPair active;
        if constexpr (pipeline) {
            active         = lead;
            const int next = key + 2 * kAttnWarps;
            if (next < k1) { lead = fetch_attn_pair(p, binding, base, next, k1, pos, lane); }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            float bias;
            if constexpr (pipeline) {
                unpack_attn4(active.k[u], kx[u]);
                unpack_attn4(active.v[u], vx[u]);
                bias = active.bias[u];
            } else {
                const int kk = u == 0 || two ? key + u : key;
                const std::int64_t row =
                    base + static_cast<std::int64_t>(detail::gemma4_kv_slot(p.kv, binding, kk)) * D;
                load4(p.k + row, i, D, kx[u]);
                load4(p.v + row, i, D, vx[u]);
                const int dist = pos - kk;
                bias           = dist < p.extent && lane < p.dr
                                     ? p.bias[static_cast<std::int64_t>(dist) * p.dr + lane]
                                     : 0.0F;
            }
#pragma unroll
            for (int hh = 0; hh < G; ++hh) {
                float t = rv[hh] * bias;
#pragma unroll
                for (int j = 0; j < 4; ++j) { t += qv[hh][j] * kx[u][j]; }
                s[u][hh] = t;
            }
        }
        if constexpr (pipeline) {
            // The first butterfly duplicates each partial in lanes l and l+16.
            // Finish one key in each half, in the same XOR order as warp_sum.
#pragma unroll
            for (int hh = 0; hh < G; ++hh) {
                float a = s[0][hh], b = s[1][hh];
                a += __shfl_xor_sync(0xffffffffU, a, 16);
                b += __shfl_xor_sync(0xffffffffU, b, 16);
                float t = lane < 16 ? a : b;
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) { t += __shfl_xor_sync(0xffffffffU, t, o); }
                if constexpr (split_weights) {
                    s[0][hh] = t;
                } else {
                    s[0][hh] = __shfl_sync(0xffffffffU, t, 0);
                    s[1][hh] = __shfl_sync(0xffffffffU, t, 16);
                }
            }
        } else {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
#pragma unroll
                for (int hh = 0; hh < G; ++hh) { s[u][hh] = warp_sum(s[u][hh]); }
            }
        }
#pragma unroll
        for (int hh = 0; hh < G; ++hh) {
            float mn, c, e0, e1;
            if constexpr (split_weights) {
                // Both halves use the same max. Broadcast the two weights instead of
                // the scores. Keep an odd tail's missing second weight exactly zero.
                const float live   = (two || lane < 16) ? s[0][hh] : -INFINITY;
                const float both   = fmaxf(live, __shfl_xor_sync(0xffffffffU, live, 16));
                mn                 = fmaxf(m[hh], both);
                c                  = expf(m[hh] - mn);
                const float weight = expf(live - mn);
                e0                 = __shfl_sync(0xffffffffU, weight, 0);
                const float second = __shfl_sync(0xffffffffU, weight, 16);
                e1                 = two ? second : 0.0F;
            } else {
                const float s1 = two ? s[1][hh] : -INFINITY;
                mn             = fmaxf(m[hh], fmaxf(s[0][hh], s1));
                c              = expf(m[hh] - mn);
                e0             = expf(s[0][hh] - mn);
                e1             = two ? expf(s1 - mn) : 0.0F;
            }
            z[hh]          = z[hh] * c + e0 + e1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[hh][j] = acc[hh][j] * c + e0 * vx[0][j] + e1 * vx[1][j];
            }
            m[hh] = mn;
        }
    }
    __shared__ float sm[kAttnWarps][G], sz[kAttnWarps][G], sacc[kAttnWarps][G][128];
#pragma unroll
    for (int hh = 0; hh < G; ++hh) {
        if (lane == 0) { sm[warp][hh] = m[hh], sz[warp][hh] = z[hh]; }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (i + j < D) { sacc[warp][hh][i + j] = acc[hh][j]; }
        }
    }
    __syncthreads();
    if (warp >= G) { return; }
    const int hh = warp, h = h0 + hh;
    float mt = -INFINITY;
    for (int w = 0; w < kAttnWarps; ++w) { mt = fmaxf(mt, sm[w][hh]); }
    const std::int64_t qh = static_cast<std::int64_t>(col) * p.q_heads + h;
    if (p.splits == 1) {
        const float sink = __bfloat162float(p.sink[qh]);
        mt               = fmaxf(mt, sink);
    }
    float zt = 0.0F, cw[kAttnWarps];
    for (int w = 0; w < kAttnWarps; ++w) {
        cw[w] = sm[w][hh] == -INFINITY ? 0.0F : expf(sm[w][hh] - mt);
        zt += sz[w][hh] * cw[w];
    }
    if (p.splits == 1) {
        zt += expf(__bfloat162float(p.sink[qh]) - mt);
        __nv_bfloat16* o = p.out + qh * D;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (i + j >= D) { continue; }
            float sum = 0;
            for (int w = 0; w < kAttnWarps; ++w) { sum += sacc[w][hh][i + j] * cw[w]; }
            o[i + j] = __float2bfloat16(sum / zt);
        }
        return;
    }
    float* part = p.part + (qh * p.splits + split) * kAttnPart;
    if (lane == 0) { part[0] = mt, part[1] = zt; }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (i + j >= D) { continue; }
        float sum = 0;
        for (int w = 0; w < kAttnWarps; ++w) { sum += sacc[w][hh][i + j] * cw[w]; }
        part[2 + i + j] = sum;
    }
}

}
namespace r6 {
__device__ __forceinline__ AttnPair fetch_attn_pair(const AttnParams& p, int binding,
                                                    std::int64_t base, int key, int k1, int pos,
                                                    int lane) {
    AttnPair pair;
    const bool two  = key + 1 < k1;
    const int first = detail::gemma4_kv_slot(p.kv, binding, key);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int kk = u == 0 || two ? key + u : key;
        int slot     = first;
        if (u && two) {
            if (!p.kv.tables) {
                slot = first + 1 == p.kv.capacity ? 0 : first + 1;
            } else {
                constexpr int mask = (1 << detail::kGemma4PageTokensLog2) - 1;
                slot = (key & mask) == mask ? detail::gemma4_kv_slot(p.kv, binding, kk) : first + 1;
            }
        }
        const std::int64_t row = base + static_cast<std::int64_t>(slot) * 128 + 4 * lane;
        pair.k[u]              = *reinterpret_cast<const uint2*>(p.k + row);
        pair.v[u]              = *reinterpret_cast<const uint2*>(p.v + row);
        const int dist         = pos - kk;
        pair.bias[u]           = dist < p.extent && lane < p.dr
                                     ? p.bias[static_cast<std::int64_t>(dist) * p.dr + lane]
                                     : 0.0F;
    }
    return pair;
}

// The batch row's keys through its binding (kv_address.h: a ring image or a page table row). Lane
// l keeps dims 4l..4l+3 of every head of the group; each warp walks its split's keys two at a
// time; the block's warps then join, and either write the output (one split) or the partial.
template <int G, bool Wide = false, bool Gate = false>
__global__ void attention_kernel(AttnParams p, const __nv_bfloat16* gate = nullptr) {
    // Replace the dependent trigger of the separate sigmoid multiply.
    if constexpr (Gate) {
        static_assert(Wide && G == 3);
        if (!threadIdx.x) pdl::trigger_dependents();
    }
    const int D = Wide ? 128 : p.d;
    const int g = blockIdx.x, col = p.first + blockIdx.y, split = blockIdx.z,
              lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int b = col / p.tokens, h0 = g * G, i = 4 * lane;
    const int pos  = p.positions[col];
    const int low  = p.window ? max(0, pos - p.window + 1) : 0;
    const int n    = pos - low + 1;
    const int span = Gate ? n : (n + p.splits - 1) / p.splits;
    const int k0 = low + split * span, k1 = min(pos + 1, k0 + span);
    // Keep the runtime rsqrt rounding, even for the full-width load path.
    const float sc          = rsqrtf(static_cast<float>(p.d));
    const int binding       = detail::gemma4_kv_binding(p.kv, b);
    const std::int64_t base = detail::gemma4_kv_plane_offset(p.kv, binding) +
                              static_cast<std::int64_t>(g) * p.kv.capacity * D;
    float qv[G][4], acc[G][4], rv[G], m[G], z[G];
#pragma unroll
    for (int hh = 0; hh < G; ++hh) {
        const std::int64_t qh = static_cast<std::int64_t>(col) * p.q_heads + h0 + hh;
        load4(p.q + qh * D, i, D, qv[hh]);
#pragma unroll
        for (int j = 0; j < 4; ++j) { qv[hh][j] *= sc, acc[hh][j] = 0.0F; }
        // The bias and the sink join the mask, after the scale (llama.cpp folds them into kq_mask).
        rv[hh] = lane < p.dr ? __bfloat162float(p.r[qh * p.dr + lane]) : 0.0F;
        m[hh] = -INFINITY, z[hh] = 0.0F;
    }
    // Three 128-channel query heads share each KV row in Inkling 2 Mini. Stage the next
    // pair while reducing this one. An odd tail loads its last valid row twice, as before.
    constexpr bool pipeline = Wide && G == 3;
    // On SM12x the extra shuffle pays for itself by avoiding one expf per head.
    constexpr bool split_weights = pipeline && NINFERNO_BUILD_ARCH / 10 == 12;
    int key                 = k0 + 2 * warp;
    AttnPair lead;
    if constexpr (pipeline) {
        if (key < k1) { lead = fetch_attn_pair(p, binding, base, key, k1, pos, lane); }
    }
    for (; key < k1; key += 2 * kAttnWarps) {
        const bool two = key + 1 < k1;
        float kx[2][4], vx[2][4], s[2][G];
        AttnPair active;
        if constexpr (pipeline) {
            active         = lead;
            const int next = key + 2 * kAttnWarps;
            if (next < k1) { lead = fetch_attn_pair(p, binding, base, next, k1, pos, lane); }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            float bias;
            if constexpr (pipeline) {
                unpack_attn4(active.k[u], kx[u]);
                unpack_attn4(active.v[u], vx[u]);
                bias = active.bias[u];
            } else {
                const int kk = u == 0 || two ? key + u : key;
                const std::int64_t row =
                    base + static_cast<std::int64_t>(detail::gemma4_kv_slot(p.kv, binding, kk)) * D;
                load4(p.k + row, i, D, kx[u]);
                load4(p.v + row, i, D, vx[u]);
                const int dist = pos - kk;
                bias           = dist < p.extent && lane < p.dr
                                     ? p.bias[static_cast<std::int64_t>(dist) * p.dr + lane]
                                     : 0.0F;
            }
#pragma unroll
            for (int hh = 0; hh < G; ++hh) {
                float t = rv[hh] * bias;
#pragma unroll
                for (int j = 0; j < 4; ++j) { t += qv[hh][j] * kx[u][j]; }
                s[u][hh] = t;
            }
        }
        if constexpr (pipeline) {
            // The first butterfly duplicates each partial in lanes l and l+16.
            // Finish one key in each half, in the same XOR order as warp_sum.
#pragma unroll
            for (int hh = 0; hh < G; ++hh) {
                float a = s[0][hh], b = s[1][hh];
                a += __shfl_xor_sync(0xffffffffU, a, 16);
                b += __shfl_xor_sync(0xffffffffU, b, 16);
                float t = lane < 16 ? a : b;
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) { t += __shfl_xor_sync(0xffffffffU, t, o); }
                if constexpr (split_weights) {
                    s[0][hh] = t;
                } else {
                    s[0][hh] = __shfl_sync(0xffffffffU, t, 0);
                    s[1][hh] = __shfl_sync(0xffffffffU, t, 16);
                }
            }
        } else {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
#pragma unroll
                for (int hh = 0; hh < G; ++hh) { s[u][hh] = warp_sum(s[u][hh]); }
            }
        }
#pragma unroll
        for (int hh = 0; hh < G; ++hh) {
            float mn, c, e0, e1;
            if constexpr (split_weights) {
                // Both halves use the same max. Broadcast the two weights instead of
                // the scores. Keep an odd tail's missing second weight exactly zero.
                const float live   = (two || lane < 16) ? s[0][hh] : -INFINITY;
                const float both   = fmaxf(live, __shfl_xor_sync(0xffffffffU, live, 16));
                mn                 = fmaxf(m[hh], both);
                c                  = expf(m[hh] - mn);
                const float weight = expf(live - mn);
                e0                 = __shfl_sync(0xffffffffU, weight, 0);
                const float second = __shfl_sync(0xffffffffU, weight, 16);
                e1                 = two ? second : 0.0F;
            } else {
                const float s1 = two ? s[1][hh] : -INFINITY;
                mn             = fmaxf(m[hh], fmaxf(s[0][hh], s1));
                c              = expf(m[hh] - mn);
                e0             = expf(s[0][hh] - mn);
                e1             = two ? expf(s1 - mn) : 0.0F;
            }
            z[hh]          = z[hh] * c + e0 + e1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[hh][j] = acc[hh][j] * c + e0 * vx[0][j] + e1 * vx[1][j];
            }
            m[hh] = mn;
        }
    }
    __shared__ float sm[kAttnWarps][G], sz[kAttnWarps][G], sacc[kAttnWarps][G][128];
#pragma unroll
    for (int hh = 0; hh < G; ++hh) {
        if (lane == 0) { sm[warp][hh] = m[hh], sz[warp][hh] = z[hh]; }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (i + j < D) { sacc[warp][hh][i + j] = acc[hh][j]; }
        }
    }
    __syncthreads();
    if (warp >= G) { return; }
    const int hh = warp, h = h0 + hh;
    float mt = -INFINITY;
    for (int w = 0; w < kAttnWarps; ++w) { mt = fmaxf(mt, sm[w][hh]); }
    const std::int64_t qh = static_cast<std::int64_t>(col) * p.q_heads + h;
    if (Gate || p.splits == 1) {
        const float sink = __bfloat162float(p.sink[qh]);
        mt               = fmaxf(mt, sink);
    }
    float zt = 0.0F, cw[kAttnWarps];
    for (int w = 0; w < kAttnWarps; ++w) {
        cw[w] = sm[w][hh] == -INFINITY ? 0.0F : expf(sm[w][hh] - mt);
        zt += sz[w][hh] * cw[w];
    }
    if (Gate || p.splits == 1) {
        zt += expf(__bfloat162float(p.sink[qh]) - mt);
        __nv_bfloat16* o = p.out + qh * D;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (i + j >= D) { continue; }
            float sum = 0;
            for (int w = 0; w < kAttnWarps; ++w) { sum += sacc[w][hh][i + j] * cw[w]; }
            // The unfused multiply consumes a BF16 context.
            const auto y = __float2bfloat16(sum / zt);
            if constexpr (Gate)
                o[i + j] = __float2bfloat16_rn(__bfloat162float(y) *
                                               sigmoid(__bfloat162float(gate[qh * D + i + j])));
            else
                o[i + j] = y;
        }
        return;
    }
    float* part = p.part + (qh * p.splits + split) * kAttnPart;
    if (lane == 0) { part[0] = mt, part[1] = zt; }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (i + j >= D) { continue; }
        float sum = 0;
        for (int w = 0; w < kAttnWarps; ++w) { sum += sacc[w][hh][i + j] * cw[w]; }
        part[2 + i + j] = sum;
    }
}

}
namespace r7 {
__device__ __forceinline__ AttnPair fetch_attn_pair(const AttnParams& p, int binding,
                                                    std::int64_t base, int key, int k1, int pos,
                                                    int lane) {
    AttnPair pair;
    const bool two  = key + 1 < k1;
    const int first = detail::gemma4_kv_slot(p.kv, binding, key);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int kk = u == 0 || two ? key + u : key;
        int slot     = first;
        if (u && two) {
            if (!p.kv.tables) {
                slot = first + 1 == p.kv.capacity ? 0 : first + 1;
            } else {
                constexpr int mask = (1 << detail::kGemma4PageTokensLog2) - 1;
                slot = (key & mask) == mask ? detail::gemma4_kv_slot(p.kv, binding, kk) : first + 1;
            }
        }
        const std::int64_t row = base + static_cast<std::int64_t>(slot) * 128 + 4 * lane;
        pair.k[u]              = *reinterpret_cast<const uint2*>(p.k + row);
        pair.v[u]              = *reinterpret_cast<const uint2*>(p.v + row);
        const int dist         = pos - kk;
        pair.bias[u]           = dist < p.extent && lane < p.dr
                                     ? p.bias[static_cast<std::int64_t>(dist) * p.dr + lane]
                                     : 0.0F;
    }
    return pair;
}

// The batch row's keys through its binding (kv_address.h: a ring image or a page table row). Lane
// l keeps dims 4l..4l+3 of every head of the group; each warp walks its split's keys two at a
// time; the block's warps then join, and either write the output (one split) or the partial.
template <int G, bool Wide = false>
__global__ void attention_kernel(AttnParams p) {
    const int D = Wide ? 128 : p.d;
    const int g = blockIdx.x, col = p.first + blockIdx.y, split = blockIdx.z,
              lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int b = col / p.tokens, h0 = g * G, i = 4 * lane;
    const int pos  = p.positions[col];
    const int low  = p.window ? max(0, pos - p.window + 1) : 0;
    const int n    = pos - low + 1;
    const int span = (n + p.splits - 1) / p.splits;
    const int k0 = low + split * span, k1 = min(pos + 1, k0 + span);
    // Keep the runtime rsqrt rounding, even for the full-width load path.
    const float sc          = rsqrtf(static_cast<float>(p.d));
    const int binding       = detail::gemma4_kv_binding(p.kv, b);
    const std::int64_t base = detail::gemma4_kv_plane_offset(p.kv, binding) +
                              static_cast<std::int64_t>(g) * p.kv.capacity * D;
    float qv[G][4], acc[G][4], rv[G], m[G], z[G];
#pragma unroll
    for (int hh = 0; hh < G; ++hh) {
        const std::int64_t qh = static_cast<std::int64_t>(col) * p.q_heads + h0 + hh;
        load4(p.q + qh * D, i, D, qv[hh]);
#pragma unroll
        for (int j = 0; j < 4; ++j) { qv[hh][j] *= sc, acc[hh][j] = 0.0F; }
        // The bias and the sink join the mask, after the scale (llama.cpp folds them into kq_mask).
        rv[hh] = lane < p.dr ? __bfloat162float(p.r[qh * p.dr + lane]) : 0.0F;
        m[hh] = -INFINITY, z[hh] = 0.0F;
    }
    // Three 128-channel query heads share each KV row in Inkling 2 Mini. Stage the next
    // pair while reducing this one. An odd tail loads its last valid row twice, as before.
    constexpr bool pipeline = Wide && G == 3;
    // On SM12x the extra shuffle pays for itself by avoiding one expf per head.
    constexpr bool split_weights = pipeline && NINFERNO_BUILD_ARCH / 10 == 12;
    int key                 = k0 + 2 * warp;
    AttnPair lead;
    if constexpr (pipeline) {
        if (key < k1) { lead = fetch_attn_pair(p, binding, base, key, k1, pos, lane); }
    }
    for (; key < k1; key += 2 * kAttnWarps) {
        const bool two = key + 1 < k1;
        float kx[2][4], vx[2][4], s[2][G];
        AttnPair active;
        if constexpr (pipeline) {
            active         = lead;
            const int next = key + 2 * kAttnWarps;
            if (next < k1) { lead = fetch_attn_pair(p, binding, base, next, k1, pos, lane); }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            float bias;
            if constexpr (pipeline) {
                unpack_attn4(active.k[u], kx[u]);
                unpack_attn4(active.v[u], vx[u]);
                bias = active.bias[u];
            } else {
                const int kk = u == 0 || two ? key + u : key;
                const std::int64_t row =
                    base + static_cast<std::int64_t>(detail::gemma4_kv_slot(p.kv, binding, kk)) * D;
                load4(p.k + row, i, D, kx[u]);
                load4(p.v + row, i, D, vx[u]);
                const int dist = pos - kk;
                bias           = dist < p.extent && lane < p.dr
                                     ? p.bias[static_cast<std::int64_t>(dist) * p.dr + lane]
                                     : 0.0F;
            }
#pragma unroll
            for (int hh = 0; hh < G; ++hh) {
                float t = rv[hh] * bias;
#pragma unroll
                for (int j = 0; j < 4; ++j) { t += qv[hh][j] * kx[u][j]; }
                s[u][hh] = t;
            }
        }
        if constexpr (pipeline) {
            // The first butterfly duplicates each partial in lanes l and l+16.
            // Finish one key in each half, in the same XOR order as warp_sum.
#pragma unroll
            for (int hh = 0; hh < G; ++hh) {
                float a = s[0][hh], b = s[1][hh];
                a += __shfl_xor_sync(0xffffffffU, a, 16);
                b += __shfl_xor_sync(0xffffffffU, b, 16);
                float t = lane < 16 ? a : b;
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) { t += __shfl_xor_sync(0xffffffffU, t, o); }
                if constexpr (split_weights) {
                    s[0][hh] = t;
                } else {
                    s[0][hh] = __shfl_sync(0xffffffffU, t, 0);
                    s[1][hh] = __shfl_sync(0xffffffffU, t, 16);
                }
            }
        } else {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
#pragma unroll
                for (int hh = 0; hh < G; ++hh) { s[u][hh] = warp_sum(s[u][hh]); }
            }
        }
#pragma unroll
        for (int hh = 0; hh < G; ++hh) {
            float mn, c, e0, e1;
            if constexpr (split_weights) {
                // Both halves use the same max. Broadcast the two weights instead of
                // the scores. Keep an odd tail's missing second weight exactly zero.
                const float live   = (two || lane < 16) ? s[0][hh] : -INFINITY;
                const float both   = fmaxf(live, __shfl_xor_sync(0xffffffffU, live, 16));
                mn                 = fmaxf(m[hh], both);
                c                  = expf(m[hh] - mn);
                const float weight = expf(live - mn);
                e0                 = __shfl_sync(0xffffffffU, weight, 0);
                const float second = __shfl_sync(0xffffffffU, weight, 16);
                e1                 = two ? second : 0.0F;
            } else {
                const float s1 = two ? s[1][hh] : -INFINITY;
                mn             = fmaxf(m[hh], fmaxf(s[0][hh], s1));
                c              = expf(m[hh] - mn);
                e0             = expf(s[0][hh] - mn);
                e1             = two ? expf(s1 - mn) : 0.0F;
            }
            z[hh]          = z[hh] * c + e0 + e1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[hh][j] = acc[hh][j] * c + e0 * vx[0][j] + e1 * vx[1][j];
            }
            m[hh] = mn;
        }
    }
    // A lane writes four adjacent features, but a lane reading the
    // partial uses every 32nd feature. Swizzle the two low bits of
    // each 32-column panel to give both accesses distinct banks.
    const auto offset = [](int col) { return Wide && G == 3 ? col ^ (col >> 5) : col; };
    __shared__ float sm[kAttnWarps][G], sz[kAttnWarps][G], sacc[kAttnWarps][G][128];
#pragma unroll
    for (int hh = 0; hh < G; ++hh) {
        if (lane == 0) { sm[warp][hh] = m[hh], sz[warp][hh] = z[hh]; }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (i + j < D) { sacc[warp][hh][offset(i + j)] = acc[hh][j]; }
        }
    }
    __syncthreads();
    if (warp >= G) { return; }
    const int hh = warp, h = h0 + hh;
    float mt = -INFINITY;
    for (int w = 0; w < kAttnWarps; ++w) { mt = fmaxf(mt, sm[w][hh]); }
    const std::int64_t qh = static_cast<std::int64_t>(col) * p.q_heads + h;
    if (p.splits == 1) {
        const float sink = __bfloat162float(p.sink[qh]);
        mt               = fmaxf(mt, sink);
    }
    float zt = 0.0F, cw[kAttnWarps];
    for (int w = 0; w < kAttnWarps; ++w) {
        cw[w] = sm[w][hh] == -INFINITY ? 0.0F : expf(sm[w][hh] - mt);
        zt += sz[w][hh] * cw[w];
    }
    if (p.splits == 1) {
        zt += expf(__bfloat162float(p.sink[qh]) - mt);
        __nv_bfloat16* o = p.out + qh * D;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (i + j >= D) { continue; }
            float sum = 0;
            for (int w = 0; w < kAttnWarps; ++w) { sum += sacc[w][hh][offset(i + j)] * cw[w]; }
            o[i + j] = __float2bfloat16(sum / zt);
        }
        return;
    }
    float* part = p.part + (qh * p.splits + split) * kAttnPart;
    if (lane == 0) { part[0] = mt, part[1] = zt; }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = Wide && G == 3 ? lane + 32 * j : i + j;
        if (col >= D) { continue; }
        float sum = 0;
        for (int w = 0; w < kAttnWarps; ++w) { sum += sacc[w][hh][offset(col)] * cw[w]; }
        part[2 + col] = sum;
    }
}

}
namespace r8 {
__device__ __forceinline__ AttnPair fetch_attn_pair(const AttnParams& p, int binding,
                                                    std::int64_t base, int key, int k1, int pos,
                                                    int lane, int origin) {
    AttnPair pair;
    const bool two  = key + 1 < k1;
    // Every visible key is within one wrap of the low end.
    const int relative = key - origin;
    const int first    = p.kv.tables
                             ? detail::gemma4_kv_slot(p.kv, binding, key)
                             : (relative >= p.kv.capacity ? relative - p.kv.capacity : relative);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int kk = u == 0 || two ? key + u : key;
        int slot     = first;
        if (u && two) {
            if (!p.kv.tables) {
                slot = first + 1 == p.kv.capacity ? 0 : first + 1;
            } else {
                constexpr int mask = (1 << detail::kGemma4PageTokensLog2) - 1;
                slot = (key & mask) == mask ? detail::gemma4_kv_slot(p.kv, binding, kk) : first + 1;
            }
        }
        const std::int64_t row = base + static_cast<std::int64_t>(slot) * 128 + 4 * lane;
        pair.k[u]              = *reinterpret_cast<const uint2*>(p.k + row);
        pair.v[u]              = *reinterpret_cast<const uint2*>(p.v + row);
        const int dist         = pos - kk;
        pair.bias[u]           = dist < p.extent && lane < p.dr
                                     ? p.bias[static_cast<std::int64_t>(dist) * p.dr + lane]
                                     : 0.0F;
    }
    return pair;
}

// The batch row's keys through its binding (kv_address.h: a ring image or a page table row). Lane
// l keeps dims 4l..4l+3 of every head of the group; each warp walks its split's keys two at a
// time; the block's warps then join, and either write the output (one split) or the partial.
template <int G, bool Wide = false>
__global__ void attention_kernel(AttnParams p) {
    const int D = Wide ? 128 : p.d;
    const int g = blockIdx.x, col = p.first + blockIdx.y, split = blockIdx.z,
              lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int b = col / p.tokens, h0 = g * G, i = 4 * lane;
    const int pos  = p.positions[col];
    const int low  = p.window ? max(0, pos - p.window + 1) : 0;
    const int n    = pos - low + 1;
    const int span = (n + p.splits - 1) / p.splits;
    const int k0 = low + split * span, k1 = min(pos + 1, k0 + span);
    // Keep the runtime rsqrt rounding, even for the full-width load path.
    const float sc          = rsqrtf(static_cast<float>(p.d));
    const int binding       = detail::gemma4_kv_binding(p.kv, b);
    const std::int64_t base = detail::gemma4_kv_plane_offset(p.kv, binding) +
                              static_cast<std::int64_t>(g) * p.kv.capacity * D;
    float qv[G][4], acc[G][4], rv[G], m[G], z[G];
#pragma unroll
    for (int hh = 0; hh < G; ++hh) {
        const std::int64_t qh = static_cast<std::int64_t>(col) * p.q_heads + h0 + hh;
        load4(p.q + qh * D, i, D, qv[hh]);
#pragma unroll
        for (int j = 0; j < 4; ++j) { qv[hh][j] *= sc, acc[hh][j] = 0.0F; }
        // The bias and the sink join the mask, after the scale (llama.cpp folds them into kq_mask).
        rv[hh] = lane < p.dr ? __bfloat162float(p.r[qh * p.dr + lane]) : 0.0F;
        m[hh] = -INFINITY, z[hh] = 0.0F;
    }
    // Three 128-channel query heads share each KV row in Inkling 2 Mini. Stage the next
    // pair while reducing this one. An odd tail loads its last valid row twice, as before.
    constexpr bool pipeline = Wide && G == 3;
    // On SM12x the extra shuffle pays for itself by avoiding one expf per head.
    constexpr bool split_weights = pipeline && NINFERNO_BUILD_ARCH / 10 == 12;
    int key                 = k0 + 2 * warp;
    const int origin             = pipeline && !p.kv.tables ? low - low % p.kv.capacity : 0;
    AttnPair lead;
    if constexpr (pipeline) {
        if (key < k1) { lead = fetch_attn_pair(p, binding, base, key, k1, pos, lane, origin); }
    }
    for (; key < k1; key += 2 * kAttnWarps) {
        const bool two = key + 1 < k1;
        float kx[2][4], vx[2][4], s[2][G];
        AttnPair active;
        if constexpr (pipeline) {
            active         = lead;
            const int next = key + 2 * kAttnWarps;
            if (next < k1) {
                lead = fetch_attn_pair(p, binding, base, next, k1, pos, lane, origin);
            }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            float bias;
            if constexpr (pipeline) {
                unpack_attn4(active.k[u], kx[u]);
                unpack_attn4(active.v[u], vx[u]);
                bias = active.bias[u];
            } else {
                const int kk = u == 0 || two ? key + u : key;
                const std::int64_t row =
                    base + static_cast<std::int64_t>(detail::gemma4_kv_slot(p.kv, binding, kk)) * D;
                load4(p.k + row, i, D, kx[u]);
                load4(p.v + row, i, D, vx[u]);
                const int dist = pos - kk;
                bias           = dist < p.extent && lane < p.dr
                                     ? p.bias[static_cast<std::int64_t>(dist) * p.dr + lane]
                                     : 0.0F;
            }
#pragma unroll
            for (int hh = 0; hh < G; ++hh) {
                float t = rv[hh] * bias;
#pragma unroll
                for (int j = 0; j < 4; ++j) { t += qv[hh][j] * kx[u][j]; }
                s[u][hh] = t;
            }
        }
        if constexpr (pipeline) {
            // The first butterfly duplicates each partial in lanes l and l+16.
            // Finish one key in each half, in the same XOR order as warp_sum.
#pragma unroll
            for (int hh = 0; hh < G; ++hh) {
                float a = s[0][hh], b = s[1][hh];
                a += __shfl_xor_sync(0xffffffffU, a, 16);
                b += __shfl_xor_sync(0xffffffffU, b, 16);
                float t = lane < 16 ? a : b;
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) { t += __shfl_xor_sync(0xffffffffU, t, o); }
                if constexpr (split_weights) {
                    s[0][hh] = t;
                } else {
                    s[0][hh] = __shfl_sync(0xffffffffU, t, 0);
                    s[1][hh] = __shfl_sync(0xffffffffU, t, 16);
                }
            }
        } else {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
#pragma unroll
                for (int hh = 0; hh < G; ++hh) { s[u][hh] = warp_sum(s[u][hh]); }
            }
        }
#pragma unroll
        for (int hh = 0; hh < G; ++hh) {
            float mn, c, e0, e1;
            if constexpr (split_weights) {
                // Both halves use the same max. Broadcast the two weights instead of
                // the scores. Keep an odd tail's missing second weight exactly zero.
                const float live   = (two || lane < 16) ? s[0][hh] : -INFINITY;
                const float both   = fmaxf(live, __shfl_xor_sync(0xffffffffU, live, 16));
                mn                 = fmaxf(m[hh], both);
                c                  = expf(m[hh] - mn);
                const float weight = expf(live - mn);
                e0                 = __shfl_sync(0xffffffffU, weight, 0);
                const float second = __shfl_sync(0xffffffffU, weight, 16);
                e1                 = two ? second : 0.0F;
            } else {
                const float s1 = two ? s[1][hh] : -INFINITY;
                mn             = fmaxf(m[hh], fmaxf(s[0][hh], s1));
                c              = expf(m[hh] - mn);
                e0             = expf(s[0][hh] - mn);
                e1             = two ? expf(s1 - mn) : 0.0F;
            }
            z[hh]          = z[hh] * c + e0 + e1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[hh][j] = acc[hh][j] * c + e0 * vx[0][j] + e1 * vx[1][j];
            }
            m[hh] = mn;
        }
    }
    __shared__ float sm[kAttnWarps][G], sz[kAttnWarps][G], sacc[kAttnWarps][G][128];
#pragma unroll
    for (int hh = 0; hh < G; ++hh) {
        if (lane == 0) { sm[warp][hh] = m[hh], sz[warp][hh] = z[hh]; }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (i + j < D) { sacc[warp][hh][i + j] = acc[hh][j]; }
        }
    }
    __syncthreads();
    if (warp >= G) { return; }
    const int hh = warp, h = h0 + hh;
    float mt = -INFINITY;
    for (int w = 0; w < kAttnWarps; ++w) { mt = fmaxf(mt, sm[w][hh]); }
    const std::int64_t qh = static_cast<std::int64_t>(col) * p.q_heads + h;
    if (p.splits == 1) {
        const float sink = __bfloat162float(p.sink[qh]);
        mt               = fmaxf(mt, sink);
    }
    float zt = 0.0F, cw[kAttnWarps];
    for (int w = 0; w < kAttnWarps; ++w) {
        cw[w] = sm[w][hh] == -INFINITY ? 0.0F : expf(sm[w][hh] - mt);
        zt += sz[w][hh] * cw[w];
    }
    if (p.splits == 1) {
        zt += expf(__bfloat162float(p.sink[qh]) - mt);
        __nv_bfloat16* o = p.out + qh * D;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (i + j >= D) { continue; }
            float sum = 0;
            for (int w = 0; w < kAttnWarps; ++w) { sum += sacc[w][hh][i + j] * cw[w]; }
            o[i + j] = __float2bfloat16(sum / zt);
        }
        return;
    }
    float* part = p.part + (qh * p.splits + split) * kAttnPart;
    if (lane == 0) { part[0] = mt, part[1] = zt; }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (i + j >= D) { continue; }
        float sum = 0;
        for (int w = 0; w < kAttnWarps; ++w) { sum += sacc[w][hh][i + j] * cw[w]; }
        part[2 + i + j] = sum;
    }
}

}
void trial(int token,int batch,int splits,int length,int layout,int variant){
 constexpr int D=128,R=16,K=8,H=24,X=1024;
 const int cols=token*batch;
 int window=layout==1?std::min(length,257):0;
 int pages=(length+63)/64,cap=window?window+token-1:layout==2?pages*batch*64:length;
 Buf<B> q(cols*H*D),r(cols*H*R),g(q.n),o(q.n),sink(cols*H),k(cap*K*D*(layout==2?1:batch)),v(k.n);
 Buf<int> pos(cols),idx(batch),table(pages*batch);
 Buf<float> bias(X*R),part(splits>1?cols*H*splits*130:1);
 auto qa=vals<B>(q.n),ra=vals<B>(r.n),ga=vals<B>(g.n,4.f),ka=vals<B>(k.n),va=vals<B>(v.n),sa=vals<B>(sink.n,1.f);
 auto ba=vals<float>(bias.n);
 auto pp=std::vector<int>(cols),ii=std::vector<int>(batch),tt=std::vector<int>(table.n);
 for(int j=0;j<cols;j++)pp[j]=length-token+j%token;
 for(int j=0;j<batch;j++)ii[j]=batch-1-j;
 for(int j=0;j<table.n;j++)tt[j]=int(table.n)-1-j;
 pos.up(pp);idx.up(ii);table.up(tt);bias.up(ba);
 q.up(qa);r.up(ra);g.up(ga);k.up(ka);v.up(va);sink.up(sa);
 AttnParams a{};a.q_heads=H;a.kv_heads=K;a.splits=splits;a.d=D;a.dr=R;a.extent=X;a.tokens=token;a.window=window;
 a.part=part.p;a.out=o.p;a.sink=sink.p;a.q=q.p;a.r=r.p;a.k=k.p;a.v=v.p;a.bias=bias.p;a.positions=pos.p;
 a.kv={cap,int64_t(cap)*K*D,layout==2?table.p:nullptr,pages,idx.p,nullptr};
 auto launch=[&](bool cand){
   dim3 grid(K,cols,splits);
   if(cand&&variant==6)r6::attention_kernel<3,true,true><<<grid,128,0,s>>>(a,g.p);
   else {
      auto fn=!cand?master::attention_kernel<3,true>:variant==7?r7::attention_kernel<3,true>:r8::attention_kernel<3,true>;
      fn<<<grid,128,0,s>>>(a);
      if(variant==6){
       int num=o.n/8;
       sigmoid_gate_mul_bf16x8_kernel<<<std::min((num+255)/256,4096),256,0,s>>>(reinterpret_cast<const Bf16x8Pack*>(g.p),reinterpret_cast<Bf16x8Pack*>(o.p),num);
      }
   }
 };
 std::vector<B> out;
 std::vector<float> partial;
 check(launch,[&](bool cand){
   auto y=o.get();auto z=part.get();
   if(!cand){out=y;partial=z;}else{compare(y,out);compare(z,partial);}
   o.reset();part.reset();
 });
 // Independent checks on three rows including both ends and the last batch row.
 for(int i:{0,H*cols/2+2,H*cols-1}){
    int col=i/H,kv=(i%H)/3,p=pp[col],binding=ii[col/token];
    int low=window?std::max(0,p-window+1):0,span=(p-low+splits)/splits;
    for(int j=0;j<splits;j++){
       int start=low+j*span,end=std::min(p+1,start+span);
       double num[D]{},den=0,peak=-INFINITY;
       for(int t=start;t<end;t++){
         int slot=layout==2?tt[binding*pages+t/64]*64+t%64:t%cap;
         int key=((layout==2?0:binding)*K*cap+kv*cap+slot)*D;
         double w=0,b=0;
         for(int d=0;d<D;d++)w+=double(float(qa[i*D+d]))*float(ka[key+d]);
         if(p-t<X)for(int d=0;d<R;d++)b+=double(float(ra[i*R+d]))*ba[(p-t)*R+d];
         double score=w/std::sqrt(double(D))+b;
         peak=std::max(peak,score);w=std::exp(score);den+=w;
         for(int d=0;d<D;d++)num[d]+=w*float(va[key+d]);
       }
       if(splits==1){
          den+=std::exp(double(float(sa[i])));
          for(int d=0;d<D;d++){
             double want=num[d]/den;
             if(variant==6)want/=1.+std::exp(-double(float(ga[i*D+d])));
             VALID(std::abs(want-float(out[i*D+d]))<.009*std::abs(want)+.000001);
          }
       }else{
          auto* row=partial.data()+(i*splits+j)*130;
          if(start>=end) {
             VALID(row[0]==-INFINITY);
             for(int d=1;d<130;d++)VALID(row[d]==0.f);
          }else{
             double scale=std::exp(-peak);
             VALID(std::abs(row[0]-peak)<.000003);
             VALID(std::abs(row[1]-den*scale)<.00001*(den*scale));
             for(int d=0;d<D;d++)VALID(std::abs(num[d]*scale-row[d+2])<.000003*(den*scale));
          }
       }
    }
 }
 bench(variant==6?"r6":variant==7?"r7":"r8",token,batch,length,splits,layout,cols*std::min(window?window:length,length)>20000?3:12,launch);
}
void run(){
 for(int layout:{0,1,2}) {
   for(int t:{1,3,7,16,24,31}){
     int batch=std::max(1,(2*sms+8*t-1)/(8*t));
     for(int len:{31,128,301,1003}) trial(t,batch,1,len,layout,6);
   }
   for(int t:{1,3,8,16}){
     int splits=std::min(16,(2*sms+8*t-1)/(8*t));
     for(int n:{7,33,157,519,1033,3007}){
        if(t>n)continue;
        for(int variant:{7,8})trial(t,1,splits,n,layout,variant);
     }
   }
 }
}
}


int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");inkl::run();CK(cudaStreamDestroy(s));return 0;}
