#include "bench.h"
template<class L,class R> void bench_restore(const char* tag, int width,int batch,int heads,int arg,int kind,int repeats,L launch,R restore){
    CK(cudaDeviceSynchronize());
    for(int i=0;i<4;i++){launch(false);launch(true);}CK(cudaGetLastError());CK(cudaStreamSynchronize(s));
    cudaGraphExec_t graphs[2];
    for(int a=0;a<2;a++){
        CK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        for(int i=0;i<repeats;i++)launch(a);
        cudaGraph_t g;CK(cudaStreamEndCapture(s,&g));CK(cudaGraphInstantiate(graphs+a,g,0));CK(cudaGraphDestroy(g));
    }
    cudaEvent_t t[2];CK(cudaEventCreate(&t[0]));CK(cudaEventCreate(&t[1]));
    for(int a=0;a<2;a++)CK(cudaGraphLaunch(graphs[a],s));
    CK(cudaStreamSynchronize(s));
    for(int j=0;j<samples;j++){
        bool flip=order_rng()&1;
        double timing[2][2];int count[2]={};
        for(int i=0;i<4;i++){
            int arm=(i==0||i==3)?flip:!flip;
            restore();
            CK(cudaEventRecord(t[0],s));CK(cudaGraphLaunch(graphs[arm],s));CK(cudaEventRecord(t[1],s));
            CK(cudaEventSynchronize(t[1]));float ms;CK(cudaEventElapsedTime(&ms,t[0],t[1]));
            timing[arm][count[arm]++]=ms*1000./repeats;
        }
        printf("%s,%u,%d,%d,%d,%d,%d,%d,%d,%d,%.7f,%.7f,%.7f,%.7f\n",
               tag,seed,width,batch,heads,arg,kind,repeats,j,int(flip),
               timing[0][0],timing[0][1],timing[1][0],timing[1][1]);
    }
    for(int a=0;a<2;a++){CK(cudaGraphExecDestroy(graphs[a]));CK(cudaEventDestroy(t[a]));}
    fflush(stdout);
}
namespace ik {
struct Inkling2ConvState {
    void* data                    = nullptr; // BF16
    std::int64_t stride           = 0;       // values between the rows of two positions, >= C
    std::int32_t rows             = 0;       // positions the ring holds: a power of two, >= 4
    std::int64_t slot_stride      = 0;       // values between two slots' planes
    const std::int32_t* slots     = nullptr;
    const std::int32_t* positions = nullptr; // device I32 [T, B]; read at column 0
    const std::int32_t* stored    = nullptr; // device I32 [B], with T + 3 <= rows; null: all T

    // The same ring's channels from `channel` on.
    [[nodiscard]] Inkling2ConvState from(std::int64_t channel) const noexcept {
        Inkling2ConvState out = *this;
        out.data              = static_cast<unsigned char*>(data) + channel * 2;
        return out;
    }
};

// The fewest rows a ring takes for calls that write each of `columns` columns.
[[nodiscard]] constexpr std::int32_t inkling2_conv_rows(std::int32_t columns) noexcept {
    std::int32_t rows = 4;
    while (rows < columns + 3) { rows *= 2; }
    return rows;
}

__device__ __forceinline__ float bf(const __nv_bfloat16* p, std::int64_t i) {
    return __bfloat162float(p[i]);
}
constexpr int kConvThreads = 256;

int conv_threads(bool dynamic, int tokens) {
    return !dynamic && tokens > 1 && tokens < 8 ? 128 : kConvThreads;
}

// With two to seven static columns, read every input before the first
// in-place store. One column keeps the original launch.
template <class Launch>
void launch_static_conv(int tokens, const Launch& launch) {
    if (tokens == 1)
        launch.template operator()<1>();
    else if (tokens <= 4)
        launch.template operator()<4>();
    else if (tokens < 8)
        launch.template operator()<7>();
    else
        launch.template operator()<8>();
}

// One batch row's ring of inputs (Inkling2ConvState), a channel at a time.
struct ConvRing {
    __nv_bfloat16* plane;
    std::int64_t stride;
    int mask, base, stored;
    bool whole; // the call writes each of its columns, else its last three

    __device__ __forceinline__ ConvRing(const Inkling2ConvState& st, int b, int tokens)
        : plane(static_cast<__nv_bfloat16*>(st.data) +
                (st.slots ? st.slots[b] : b) * st.slot_stride),
          stride(st.stride), mask(st.rows - 1),
          base(st.positions[static_cast<std::int64_t>(b) * tokens]),
          stored(st.stored ? st.stored[b] : tokens), whole(tokens + 3 <= st.rows) {}

    // The place of channel c's input `t` columns into the call (t < 0: before it).
    __device__ __forceinline__ __nv_bfloat16& at(int t, int c) const {
        return plane[((base + t) & mask) * stride + c];
    }

    __device__ __forceinline__ float read(int t, int c) const { return __bfloat162float(at(t, c)); }

    __device__ __forceinline__ void write(int t, int c, float x) const {
        at(t, c) = __float2bfloat16(x);
    }
};

template <int kStep, bool Dynamic, bool Add = false, bool Tile = false>
__device__ __forceinline__ void
apply_conv(const __nv_bfloat16* x, const float* w, const __nv_bfloat16* taps, int heads,
           Inkling2ConvState st, __nv_bfloat16* out, int channels, int tokens, float scale,
           const __nv_bfloat16* residual, float* filtered = nullptr, int kv_head = 0,
           int sequence = 0) {
    const int block = filtered ? kv_head : int(blockIdx.x);
    const int c = block * blockDim.x + threadIdx.x, b = filtered ? sequence : int(blockIdx.y);
    if (c >= channels) { return; }
    const int head = Dynamic ? c / (channels / heads) : 0;
    const ConvRing ring(st, b, tokens);
    x += static_cast<std::int64_t>(b) * tokens * channels;
    out += static_cast<std::int64_t>(b) * tokens * channels;
    if constexpr (Add) residual += static_cast<std::int64_t>(b) * tokens * channels;
    if constexpr (Dynamic) { taps += static_cast<std::int64_t>(b) * tokens * heads * 4; }
    const int first = Tile ? int(blockIdx.z) * kStep : 0;
    float u0, u1, u2;
    if (first == 0) {
        u0 = ring.read(-3, c);
        u1 = ring.read(-2, c);
        u2 = ring.read(-1, c);
    } else {
        u0 = bf(x, std::int64_t(first - 3) * channels + c);
        u1 = bf(x, std::int64_t(first - 2) * channels + c);
        u2 = bf(x, std::int64_t(first - 1) * channels + c);
    }
    const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    // A channel owns its history for the entire sequence. Bring the raw inputs in
    // together before any in-place stores, then advance the history in token order.
    for (int start = first; start < tokens;) {
        float raw[kStep], coeff[kStep][4], skip[kStep];
#pragma unroll
        for (int j = 0; j < kStep; ++j) {
            if (start + j < tokens) {
                if constexpr (Add) skip[j] = bf(residual, std::int64_t(start + j) * channels + c);
                raw[j] = bf(x, static_cast<std::int64_t>(start + j) * channels + c);
                if constexpr (Dynamic) {
                    const std::int64_t tb =
                        (static_cast<std::int64_t>(start + j) * heads + head) * 4;
#pragma unroll
                    for (int lag = 0; lag < 4; ++lag) coeff[j][lag] = bf(taps, tb + lag);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < kStep; ++j) {
            const int t = start + j;
            if (t >= tokens) { break; }
            const std::int64_t i = static_cast<std::int64_t>(t) * channels + c;
            const float xt       = raw[j];
            float y              = xt + w0 * u0 + w1 * u1 + w2 * u2 + w3 * xt;
            if constexpr (Dynamic) {
                // lag 0 reads u[t], lag 1 u[t-1], lag 2 u[t-2], lag 3 u[t-3]
                y += coeff[j][0] * xt + coeff[j][1] * u2 + coeff[j][2] * u1 + coeff[j][3] * u0;
            }
            const auto v = __float2bfloat16(y * scale);
            if constexpr (Add) {
                out[i] = __float2bfloat16(skip[j] + __bfloat162float(v));
            } else if (filtered) {
                // A short K/V head is consumed by this block after the BF16 boundary.
                filtered[(t - first) * 128 + threadIdx.x] = __bfloat162float(v);
            } else {
                out[i] = v;
            }
            if (ring.whole && t < ring.stored) { ring.write(t, c, xt); }
            u0 = u1;
            u1 = u2;
            u2 = xt;
        }
        // launch_static_conv covers the entire short sequence. Dynamic taps
        // still advance one step at a time, and long calls use steps of eight.
        if (Tile || filtered || kStep == 4 || kStep == 7 || tokens - start <= kStep) { break; }
        start += kStep;
    }
    if (ring.whole) { return; }
    if constexpr (Tile) {
        // Tile zero alone reads the ring and writes the last inputs to it. Later tiles read the
        // three preceding inputs from the disjoint, immutable source.
        if (first != 0) return;
        u0 = bf(x, std::int64_t(tokens - 3) * channels + c);
        u1 = bf(x, std::int64_t(tokens - 2) * channels + c);
        u2 = bf(x, std::int64_t(tokens - 1) * channels + c);
    }
    ring.write(tokens - 3, c, u0);
    ring.write(tokens - 2, c, u1);
    ring.write(tokens - 1, c, u2);
}

template <int kStep, bool Dynamic, bool Add = false, bool Tile = false>
__global__ void conv_kernel(const __nv_bfloat16* x, const float* w, const __nv_bfloat16* taps,
                            int heads, Inkling2ConvState st, __nv_bfloat16* out, int channels,
                            int tokens, float scale, const __nv_bfloat16* residual) {
    apply_conv<kStep, Dynamic, Add, Tile>(x, w, taps, heads, st, out, channels, tokens, scale,
                                          residual);
}

struct ConvPlane {
    __nv_bfloat16* data;
    const float* weight;
    const __nv_bfloat16* taps;
    Inkling2ConvState state;
};

// A block owns 32 channels of one sequence for the entire call. Each
// warp supplies the raw input for one token, before any in-place stores. The
// call is longer than the ring: it writes its last three inputs.
template <int Strip, bool Dynamic>
__global__ void conv_strip_kernel(ConvPlane key, ConvPlane value, int channels, int tokens,
                                  int heads, float scale) {
    const auto p = blockIdx.z == 0 ? key : value;
    const int b = blockIdx.y, c = blockIdx.x * 32 + threadIdx.x % 32;
    const int lane = threadIdx.x % 32, r = threadIdx.x / 32;
    const int head = Dynamic ? c / (channels / heads) : 0;
    const ConvRing ring(p.state, b, tokens);
    const auto base = std::int64_t(b) * tokens;
    __shared__ float history[Strip + 3][32];
    float carry    = r < 3 ? ring.read(r - 3, c) : 0.f;
    const float w0 = p.weight[4 * c], w1 = p.weight[4 * c + 1], w2 = p.weight[4 * c + 2],
                w3 = p.weight[4 * c + 3];
    for (int start = 0;; start += Strip) {
        const int n      = min(Strip, tokens - start);
        const auto token = base + start + r;
        const auto i     = token * channels + c;
        const float x    = r < n ? bf(p.data, i) : 0.f;
        float a0, a1, a2, a3;
        if constexpr (Dynamic) {
            if (r < n) {
                const auto tap = (token * heads + head) * 4;
                a0             = bf(p.taps, tap);
                a1             = bf(p.taps, tap + 1);
                a2             = bf(p.taps, tap + 2);
                a3             = bf(p.taps, tap + 3);
            }
        }
        if (r < 3) history[r][lane] = carry;
        history[r + 3][lane] = x;
        __syncthreads();
        if (r < n) {
            const float u0 = history[r][lane], u1 = history[r + 1][lane], u2 = history[r + 2][lane];
            float y = x + w0 * u0 + w1 * u1 + w2 * u2 + w3 * x;
            if constexpr (Dynamic) y += a0 * x + a1 * u2 + a2 * u1 + a3 * u0;
            p.data[i] = __float2bfloat16(y * scale);
        }
        if (r < 3) carry = history[n + r][lane];
        if (tokens - start <= Strip) break;
        __syncthreads();
    }
    if (r < 3) ring.write(tokens - 3 + r, c, carry);
}

template <int Step, bool Dynamic>
__global__ void conv_pair_kernel(ConvPlane key, ConvPlane value, int channels, int tokens,
                                 int heads, float scale) {
    const auto p = blockIdx.z == 0 ? key : value;
    apply_conv<Step, Dynamic, false>(p.data, p.weight, p.taps, heads, p.state, p.data, channels,
                                     tokens, scale, nullptr);
}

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

// Tile zero reads and updates short history. Every later tile
// takes its halo from the original projection, which stays immutable.
template <int Step, bool Dynamic>
__global__ void filter_cache_kernel(const __grid_constant__ StripeParams p, ConvPlane key,
                                    ConvPlane value, float scale) {
    const int row = blockIdx.x, b = blockIdx.y, tokens = p.cache.tokens;
    const bool v     = row >= p.kv_heads;
    const int head   = row - (v ? p.kv_heads : 0);
    const auto plane = v ? value : key;
    __shared__ float part[Step * 128];
    apply_conv<Step, Dynamic, false, true>(plane.data, plane.weight, plane.taps, p.kv_heads,
                                           plane.state, plane.data, p.kv_heads * 128, tokens, scale,
                                           nullptr, part, head, b);
    __syncthreads();
    const auto& a  = p.cache.kv;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int j = 0; j < Step; j += 4) {
        const int i = j + (threadIdx.x >> 5);
        const int t = blockIdx.z * Step + i;
        if (t >= tokens || !detail::gemma4_kv_stores(a, b, t)) continue;
        const int binding = detail::gemma4_kv_binding(a, b);
        const int slot    = detail::gemma4_kv_slot(a, binding, p.positions[b * tokens + t]);
        auto* dst = (v ? p.cache.value : p.cache.key) + detail::gemma4_kv_plane_offset(a, binding) +
                    (std::int64_t(head) * a.capacity + slot) * 128;
        float z[4], sq = 0.f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            z[d] = part[128 * i + 32 * d + lane];
            sq += z[d] * z[d];
        }
        sq                 = warp_sum(sq);
        const float factor = v ? rsqrtf(sq / 128 + p.eps) : p.qk_clip / fmaxf(sqrtf(sq), p.qk_clip);
#pragma unroll
        for (int d = 0; d < 4; ++d) dst[32 * d + lane] = __float2bfloat16(z[d] * factor);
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
 const bool many=direct;
 const int C=hv*128, rows=many?inkling2_conv_rows(T):4, stride=2*C+11, step=rows*stride+19;
 Buf<B> ring(size_t(batch)*step),taps(size_t(cols)*hv*8),orig(x.n),old_ring(ring.n);
 Buf<float> gains(C*8);
 auto dw=vals<float>(C*8,.5f);
 auto tv=vals<B>(taps.n,.35f);
 auto init=vals<B>(ring.n,1.f);
 auto after=init;
 for(int b=0;b<batch;b++)for(int j=0;j<T;j++)if(many?j<ss[b]:j>=T-3){
    int a=ii[b]*step+((pp[b*T]+j)&(rows-1))*stride;
    for(int d=0;d<C;d++){
       after[a+d]=input[qN+(b*T+j)*C+d];
       after[a+C+d]=input[qN+kN+(b*T+j)*C+d];
    }
 }
 gains.up(dw);taps.up(tv);ring.up(init);orig.up(input);old_ring.up(init);
 const auto restore=[&](){
   CK(cudaMemcpyAsync(x.p,orig.p,x.n*2,cudaMemcpyDeviceToDevice,s));
   CK(cudaMemcpyAsync(ring.p,old_ring.p,ring.n*2,cudaMemcpyDeviceToDevice,s));
 };
 Inkling2ConvState st{ring.p,stride,rows,step,idx.p,pos.p,many?stored.p:nullptr};
 ConvPlane k{p.k,gains.p,full?taps.p:nullptr,st},v{p.v,gains.p+4*C,full?taps.p+cols*hv*4:nullptr,st.from(C)};
 const float scale=1.f/std::sqrt(full?9.f:5.f);
 const bool strips=T>rows-3&&C*batch<=64*sms;
 const bool packed=h*cols>=64*sms;
 for(int mode:{4,8,16}){
  auto launch=[&](bool cand){
   if(!cand){
     if(strips){
        auto fn=full?conv_strip_kernel<16,true>:conv_strip_kernel<16,false>;
        fn<<<dim3(C/32,batch,2),512,0,s>>>(k,v,C,T,hv,scale);
     }else{
        auto fn=full?conv_pair_kernel<1,true>:conv_pair_kernel<8,false>;
        fn<<<dim3((C+255)/256,batch,2),256,0,s>>>(k,v,C,T,hv,scale);
     }
     if(packed)prepare_two_queries_kernel<<<dim3((h/2+hv*2+3)/4,cols),128,0,s>>>(p);
     else prepare_to_cache_kernel<<<dim3((h+hv*2+3)/4,cols),128,0,s>>>(p);
   }else{
      auto fn=mode==4?(full?filter_cache_kernel<4,true>:filter_cache_kernel<4,false>):
              mode==8?(full?filter_cache_kernel<8,true>:filter_cache_kernel<8,false>):
                      (full?filter_cache_kernel<16,true>:filter_cache_kernel<16,false>);
      fn<<<dim3(hv*2,batch,(T+mode-1)/mode),128,0,s>>>(p,k,v,scale);
      prepare_to_cache_kernel<<<dim3(h/4,cols),128,0,s>>>(p);
   }
  };
  p.alpha=.17f;p.qk_clip=3.f;p.rel_clip_value=1.5f;
  weights.up(w);x.up(input);cache.reset();ring.up(init);
  std::vector<B> expected,saved;
  check(launch,[&](bool cand){
    auto X=x.get(),Y=cache.get();
    compare(after,ring.get());
    if(cand){
      auto should=expected;
      std::copy(input.begin()+qN,input.begin()+qN+2*kN,should.begin()+qN);
      compare(X,should);compare(Y,saved);
    }
    else {expected=X;saved=Y;}
    x.up(input);cache.reset();ring.up(init);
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
      z[i]=g*float(input[off+i]);
      if(type==1||type==2){
        int c1=j*128+i;
        auto at=[&](int u){
          return double(float(u<0?init[ii[b]*step+((pp[b*T]+u)&(rows-1))*stride+(type-1)*C+c1]:
                      input[qN+(type-1)*kN+(b*T+u)*C+c1]));
        };
        double y=z[i];
        for(int r=0;r<4;r++){
          y+=dw[((type-1)*C+c1)*4+r]*at(t%T-3+r);
          if(full)y+=double(float(tv[((type-1)*cols*hv+t*hv+j)*4+r]))*at(t%T-r);
        }
        y/=std::sqrt(full?9.:5.);
        VALID(std::abs(y-float(expected[off+i]))<2e-6+.004*std::abs(y));
        z[i]=double(float(expected[off+i]));
      }
      sq+=z[i]*z[i];
     }
     double limit=type==3?1.5:3.;
     double scale=type==2?1./std::sqrt(sq/d+1e-6):limit/std::max(limit,std::sqrt(sq))*(type==1?1.:tau);
     for(int i=0;i<dim;++i){
      double want=z[i]*scale;
      double tol=1e-5+.005*std::abs(want);
      bool kv=type==1||type==2;
      if(!kv) VALID(std::abs(want-float(expected[off+i]))<tol);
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
  auto label="v43s"+std::to_string(mode);
  bench_restore(label.c_str(),T,batch,h,int(strips),layout+2*int(many)+4*int(full)+8*int(packed),cols>256?3:7,launch,restore);
 }
}
void run(){
 for(int layout:{0,1})for(int full:{0,1})for(int h:{12,24})for(int b:{1,3})
  for(int t:{129,257,512,901}){
    if(t*b>1800)continue;
    trial(t,b,h,h/3,layout,full,b>1&&layout==0);
  }
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");ik::run();CK(cudaStreamDestroy(s));return 0;}
