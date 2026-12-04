// ninferno::ops - the Qwen4 hyper-connection Ops (contracts in ninferno/ops/qwen4_hc.h).
//
// Decode and verify (T <= 16): two kernels a mix.
//   down_kernel  a CTA = 20 rows of the down weight x one 512-value slice of K (one stream's
//                quarter at H 2048): 13 x 16 = 208 CTAs. It issues its weight loads first, then
//                applies the entry update to its slice of R (row group 0 writes R'), sums the
//                slice's squares, stages gamma * R' in shared memory and takes its rows' partial
//                dots. The slices' partials and squares go to the workspace; the last CTA of the
//                row group (a ticket) sums them in a fixed order, scaling each slice by its
//                stream's 1/rms: y = 1/4 sum_s rstd_s sum_{k in s} down[n,k] gamma[k] R'[k].
//   up_kernel    a CTA = 8 channels, a warp = one channel's 4 rows (s*H + c): 256 CTAs. The gate
//                rows' dots, then mixed[c] = 1/4 sum_s R'[sH+c] rstd_s gamma[sH+c] sigmoid(gate).
// Each weight byte is read once for all T columns; weights are decoded 8 values a lane-step.
//
// Prefill (T > 16): entry_norm_kernel (R', 1/rms, BF16 xn), linear(down), lo_inject_kernel,
// linear(up), gate_mix_kernel.
#include "ninferno/ops/qwen4_hc.h"

#include "core/device.h" // CUDA_CHECK
#include "core/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninferno::ops {
namespace {

constexpr int S = kQwen4HcStreams;
constexpr int L = kQwen4HcRank;

void need(bool ok, const char* op, const std::string& what) {
    if (!ok) { throw std::invalid_argument(std::string(op) + ": " + what); }
}

bool is_f32(const Tensor& t) {
    return t.data != nullptr && t.dtype == DType::FP32 && t.is_contiguous();
}

bool is_bf16(const Tensor& t) {
    return t.data != nullptr && t.dtype == DType::BF16 && t.is_contiguous();
}

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0F / (1.0F + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffffU, v, o); }
    return v;
}

__device__ __forceinline__ float bf16_lo(unsigned w) { return __uint_as_float(w << 16); }

__device__ __forceinline__ float bf16_hi(unsigned w) { return __uint_as_float(w & 0xffff0000U); }

__device__ __forceinline__ float half_word(unsigned bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits & 0xffffU)));
}

__device__ __forceinline__ unsigned byte_of(const uint2& q, int j) {
    return ((j < 4 ? q.x : q.y) >> (8 * (j & 3))) & 0xffU;
}

// ---------------------------------------------------------------------------------------------
// Weight access: 8 consecutive K values of one row a lane-step (k0 % 8 == 0).

enum class Fmt : int { Q8, Bf16, Q4K, Q5K, Q6K };

struct WRef {
    const std::uint8_t* codes  = nullptr;
    const std::uint8_t* high   = nullptr;
    const std::uint8_t* scales = nullptr;
    long long row_stride       = 0; // code bytes a row
    int blocks                 = 0; // Q8: 32-value groups a row; ggml: 256-value blocks a row
};

template <Fmt F>
struct Raw;

template <>
struct Raw<Fmt::Q8> {
    uint2 q;
    unsigned s;
};

template <>
struct Raw<Fmt::Bf16> {
    uint4 v;
};

template <>
struct Raw<Fmt::Q4K> {
    uint2 q;
    uint4 head;
};

template <>
struct Raw<Fmt::Q5K> {
    uint2 q, h;
    uint4 head;
};

template <>
struct Raw<Fmt::Q6K> {
    uint2 ql, qh;
    int sc;
    unsigned d;
};

template <Fmt F>
__device__ __forceinline__ Raw<F> load_raw(const WRef& w, int row, int k0) {
    Raw<F> r{};
    if constexpr (F == Fmt::Q8) {
        r.q = __ldg(reinterpret_cast<const uint2*>(w.codes + row * w.row_stride + k0));
        r.s = __ldg(reinterpret_cast<const unsigned short*>(w.scales) +
                    static_cast<long long>(row) * w.blocks + (k0 >> 5));
    } else if constexpr (F == Fmt::Bf16) {
        r.v = __ldg(reinterpret_cast<const uint4*>(w.codes + row * w.row_stride + 2LL * k0));
    } else if constexpr (F == Fmt::Q4K || F == Fmt::Q5K) {
        constexpr int bb      = F == Fmt::Q4K ? 144 : 176;
        constexpr int qoff    = F == Fmt::Q4K ? 16 : 48;
        const std::uint8_t* b = w.codes + row * w.row_stride + (k0 >> 8) * bb;
        const int p = k0 & 255, sb = p >> 5, l = p & 31;
        r.head = __ldg(reinterpret_cast<const uint4*>(b));
        r.q    = __ldg(reinterpret_cast<const uint2*>(b + qoff + (sb >> 1) * 32 + l));
        if constexpr (F == Fmt::Q5K) { r.h = __ldg(reinterpret_cast<const uint2*>(b + 16 + l)); }
    } else {
        const long long blk   = static_cast<long long>(row) * w.blocks + (k0 >> 8);
        const std::uint8_t* c = w.codes + blk * 192;
        const int p = k0 & 255, half = p >> 7, qq = (p & 127) >> 5, l = p & 31;
        r.ql = __ldg(reinterpret_cast<const uint2*>(c + 64 * half + 32 * (qq & 1) + l));
        r.qh = __ldg(reinterpret_cast<const uint2*>(c + 128 + 32 * half + l));
        r.sc = static_cast<signed char>(__ldg(w.high + blk * 16 + 8 * half + 2 * qq + l / 16));
        r.d  = __ldg(reinterpret_cast<const unsigned short*>(w.scales) + blk);
    }
    return r;
}

// Q4_K / Q5_K sub-block j's 6-bit scale and min (ggml get_scale_min_k4) from the block head.
__device__ __forceinline__ unsigned kq_byte(const uint4& head, int i) {
    const unsigned w = i < 4 ? head.y : (i < 8 ? head.z : head.w);
    return (w >> (8 * (i & 3))) & 0xffU;
}

__device__ __forceinline__ void kq_scale_min(const uint4& head, int j, float& sc, float& m) {
    unsigned s, mm;
    if (j < 4) {
        s  = kq_byte(head, j) & 63U;
        mm = kq_byte(head, j + 4) & 63U;
    } else {
        s  = (kq_byte(head, j + 4) & 0xfU) | ((kq_byte(head, j - 4) >> 6) << 4);
        mm = (kq_byte(head, j + 4) >> 4) | ((kq_byte(head, j) >> 6) << 4);
    }
    sc = static_cast<float>(s);
    m  = static_cast<float>(mm);
}

template <Fmt F>
__device__ __forceinline__ void decode(const Raw<F>& r, int k0, float (&v)[8]) {
    if constexpr (F == Fmt::Q8) {
        const float d = half_word(r.s);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = static_cast<float>(static_cast<signed char>(byte_of(r.q, j))) * d;
        }
    } else if constexpr (F == Fmt::Bf16) {
        const unsigned w[4] = {r.v.x, r.v.y, r.v.z, r.v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[2 * j]     = bf16_lo(w[j]);
            v[2 * j + 1] = bf16_hi(w[j]);
        }
    } else if constexpr (F == Fmt::Q4K || F == Fmt::Q5K) {
        const int sb = (k0 & 255) >> 5;
        float sc, m;
        kq_scale_min(r.head, sb, sc, m);
        const float d = half_word(r.head.x) * sc, dm = half_word(r.head.x >> 16) * m;
        const int shift = (sb & 1) * 4;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned q = (byte_of(r.q, j) >> shift) & 0xfU;
            if constexpr (F == Fmt::Q5K) { q |= ((byte_of(r.h, j) >> sb) & 1U) << 4; }
            v[j] = d * static_cast<float>(q) - dm;
        }
    } else {
        const int qq  = ((k0 & 255) & 127) >> 5;
        const float d = half_word(r.d) * static_cast<float>(r.sc);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned ql = byte_of(r.ql, j);
            const unsigned lo = (qq >= 2 ? ql >> 4 : ql) & 0xfU;
            const unsigned hi = (byte_of(r.qh, j) >> (2 * qq)) & 3U;
            v[j]              = d * static_cast<float>(static_cast<int>(lo | (hi << 4)) - 32);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Decode / verify kernels.

constexpr int kThreads      = 256;
constexpr int kDownRows     = 20;                                      // rows a CTA
constexpr int kDownSlice    = 512;                                     // K values a CTA
constexpr int kDownSteps    = kDownRows * (kDownSlice / 8) / kThreads; // lane-steps a thread
constexpr int kUpChannels   = kThreads / 32;                           // a warp a channel
constexpr int kMaxRowGroups = 16;

static_assert(kDownSteps * kThreads * 8 == kDownRows * kDownSlice, "whole lane-steps");

struct DownParams {
    WRef w;
    int n = 0, hidden = 0, tokens = 0;
    float eps                  = 0;
    int entry                  = 0;
    const float* res_in        = nullptr;
    const __nv_bfloat16* block = nullptr;
    const float* inj_in        = nullptr;
    float* res_out             = nullptr; // null: Plain (nothing written)
    const float* gamma         = nullptr;
    float* part                = nullptr; // [rg][split][row][TB]
    float* ss_part             = nullptr; // [rg][split][TB]
    int* tickets               = nullptr; // [rg]
    float* lo                  = nullptr; // [T][256]
    float* inject              = nullptr; // [T][4]
    float* rstd                = nullptr; // [T][4]
};

// Sums N values (a power of two <= 32) over the warp, one result a lane: lane l returns the warp
// sum of v[l & (N - 1)] (recursive halving: N - 1 shuffles, then log2(32 / N) for the rest).
template <int N>
__device__ __forceinline__ float reduce_scatter(float (&v)[N], int lane) {
#pragma unroll
    for (int c = N; c > 1; c >>= 1) {
        const int o      = c >> 1;
        const bool upper = (lane & o) != 0;
#pragma unroll
        for (int i = 0; i < c / 2; ++i) {
            const float send = upper ? v[i] : v[i + c / 2];
            const float keep = upper ? v[i + c / 2] : v[i];
            v[i]             = keep + __shfl_xor_sync(0xffffffffU, send, o);
        }
    }
#pragma unroll
    for (int o = N; o < 32; o <<= 1) { v[0] += __shfl_xor_sync(0xffffffffU, v[0], o); }
    return v[0];
}

// The entry update of the two consecutive values k, k + 1 (k even, one stream) of every column
// t < TB; columns past the call's repeat its last one (no conditional loads: every column's
// loads are in flight together).
template <int E, int TB>
__device__ __forceinline__ void stage_entry(const DownParams& p, int k, int stream,
                                            float2 (&r)[TB]) {
    const int K = S * p.hidden;
    const int c = k - stream * p.hidden;
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        const int tt       = min(t, p.tokens - 1);
        const long long at = static_cast<long long>(tt) * K + k;
        if constexpr (E == static_cast<int>(Qwen4HcEntry::Plain)) {
            r[t] = __ldcg(reinterpret_cast<const float2*>(p.res_in + at));
        } else if constexpr (E == static_cast<int>(Qwen4HcEntry::Widen)) {
            r[t] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p.block + at));
        } else {
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                p.block + static_cast<long long>(tt) * p.hidden + c));
            if constexpr (E == static_cast<int>(Qwen4HcEntry::Init)) {
                r[t] = b;
            } else {
                const float w  = 2.0F * sigmoidf_(p.inj_in[tt * S + stream]);
                const float2 x = __ldcg(reinterpret_cast<const float2*>(p.res_in + at));
                r[t]           = make_float2(fmaf(w, b.x, x.x), fmaf(w, b.y, x.y));
            }
        }
    }
}

template <Fmt F, int TB>
__global__ void __launch_bounds__(kThreads) down_kernel(DownParams p) {
    __shared__ __align__(16) float act[TB][kDownSlice];
    __shared__ float red[kDownRows][2][TB];
    __shared__ float warp_ss[kThreads / 32][TB];
    __shared__ float rstd_s[S][TB];
    __shared__ int last;
    const int rg = blockIdx.x, split = blockIdx.y, splits = gridDim.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int k_base = split * kDownSlice;
    const int row0   = rg * kDownRows;
    const int K      = S * p.hidden;

    // The weight loads first: they depend on nothing the previous kernel writes.
    Raw<F> raw[kDownSteps];
#pragma unroll
    for (int i = 0; i < kDownSteps; ++i) {
        const int ws  = i * (kThreads / 32) + warp;
        const int row = min(row0 + (ws >> 1), p.n - 1); // rows past N: read, never stored
        raw[i]        = load_raw<F>(p.w, row, k_base + (ws & 1) * 256 + lane * 8);
    }
    // Programmatic dependent launch (sm_90+): the weight stream above starts under the previous
    // kernel's tail; nothing it writes is read before this wait. The next kernel (the up
    // projection) may start its own weight loads now.
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();

    // The entry update of the slice, its squares, gamma * R' to shared memory.
    const int stream = k_base / p.hidden;
    const int k      = k_base + 2 * tid;
    const float2 g   = *reinterpret_cast<const float2*>(p.gamma + k);
    float2 r[TB];
    switch (p.entry) {
    case static_cast<int>(Qwen4HcEntry::Combine):
        stage_entry<static_cast<int>(Qwen4HcEntry::Combine), TB>(p, k, stream, r);
        break;
    case static_cast<int>(Qwen4HcEntry::Init):
        stage_entry<static_cast<int>(Qwen4HcEntry::Init), TB>(p, k, stream, r);
        break;
    case static_cast<int>(Qwen4HcEntry::Widen):
        stage_entry<static_cast<int>(Qwen4HcEntry::Widen), TB>(p, k, stream, r);
        break;
    default:
        stage_entry<static_cast<int>(Qwen4HcEntry::Plain), TB>(p, k, stream, r);
        break;
    }
    float ss[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        const bool on = t < p.tokens;
        if (on && p.res_out != nullptr && rg == 0) {
            *reinterpret_cast<float2*>(p.res_out + static_cast<long long>(t) * K + k) = r[t];
        }
        ss[t] = on ? fmaf(r[t].x, r[t].x, r[t].y * r[t].y) : 0.0F;
        *reinterpret_cast<float2*>(&act[t][2 * tid]) =
            on ? make_float2(r[t].x * g.x, r[t].y * g.y) : make_float2(0.0F, 0.0F);
    }
    {
        const float v = reduce_scatter<TB>(ss, lane);
        if (lane < TB) { warp_ss[warp][lane] = v; }
    }
    __syncthreads();
    if (tid < TB) {
        float sum = 0.0F;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) { sum += warp_ss[w][tid]; }
        p.ss_part[(rg * splits + split) * TB + tid] = sum;
    }

    // The rows' partial dots over the slice (columns past the call's dot zeros).
#pragma unroll
    for (int i = 0; i < kDownSteps; ++i) {
        const int ws = i * (kThreads / 32) + warp;
        const int rr = ws >> 1, half = ws & 1;
        const int kk = half * 256 + lane * 8;
        float v[8];
        decode<F>(raw[i], k_base + kk, v);
        float acc[TB];
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const float4 a0 = *reinterpret_cast<const float4*>(&act[t][kk]);
            const float4 a1 = *reinterpret_cast<const float4*>(&act[t][kk + 4]);
            float d         = v[0] * a0.x;
            d               = fmaf(v[1], a0.y, d);
            d               = fmaf(v[2], a0.z, d);
            d               = fmaf(v[3], a0.w, d);
            d               = fmaf(v[4], a1.x, d);
            d               = fmaf(v[5], a1.y, d);
            d               = fmaf(v[6], a1.z, d);
            acc[t]          = fmaf(v[7], a1.w, d);
        }
        const float sum = reduce_scatter<TB>(acc, lane);
        if (lane < TB) { red[rr][half][lane] = sum; }
    }
    __syncthreads();
    for (int idx = tid; idx < kDownRows * TB; idx += kThreads) {
        const int rr = idx / TB, t = idx % TB;
        p.part[((rg * splits + split) * kDownRows + rr) * TB + t] = red[rr][0][t] + red[rr][1][t];
    }

    // The last CTA of the row group sums the slices in a fixed order.
    __threadfence();
    __syncthreads();
    if (tid == 0) { last = atomicAdd(&p.tickets[rg], 1) == splits - 1; }
    __syncthreads();
    if (!last) { return; }
    __threadfence();
    const int per_stream = p.hidden / kDownSlice;
    if (tid < S * TB) {
        const int s = tid / TB, t = tid % TB;
        float sum = 0.0F;
        for (int j = 0; j < per_stream; ++j) {
            sum += __ldcg(p.ss_part + (rg * splits + s * per_stream + j) * TB + t);
        }
        const float rs = rsqrtf(sum / static_cast<float>(p.hidden) + p.eps);
        rstd_s[s][t]   = rs;
        if (rg == 0 && t < p.tokens) { p.rstd[t * S + s] = rs; }
    }
    __syncthreads();
    for (int idx = tid; idx < kDownRows * TB; idx += kThreads) {
        const int rr = idx / TB, t = idx % TB, n = row0 + rr;
        if (n >= p.n || t >= p.tokens) { continue; }
        float y = 0.0F;
        for (int j = 0; j < splits; ++j) {
            y = fmaf(rstd_s[j / per_stream][t],
                     __ldcg(p.part + ((rg * splits + j) * kDownRows + rr) * TB + t), y);
        }
        y *= 1.0F / S;
        if (n < L) {
            p.lo[t * L + n] = y * sigmoidf_(y);
        } else {
            p.inject[t * S + (n - L)] = y;
        }
    }
    if (tid == 0) { p.tickets[rg] = 0; }
}

struct UpParams {
    WRef w;
    int hidden = 0, tokens = 0;
    const float* lo    = nullptr;
    const float* rstd  = nullptr;
    const float* res   = nullptr;
    const float* gamma = nullptr;
    __nv_bfloat16* out = nullptr;
};

// A warp a channel c: value j = s * TB + t of the warp is gate row s * H + c at column t. With
// N = 4 TB values, a lane ends up owning value (lane & 31) + 32 h for h < N / 32 (or lane & (N-1)).
template <Fmt F, int TB>
__global__ void __launch_bounds__(kThreads) up_kernel(UpParams p) {
    constexpr int N  = S * TB;
    constexpr int NC = N < 32 ? N : 32; // values a reduce_scatter chunk
    constexpr int CH = N / NC;          // chunks
    __shared__ __align__(16) float los[TB][L];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int c = blockIdx.x * kUpChannels + warp;
    const int K = S * p.hidden;
    Raw<F> raw[S];
#pragma unroll
    for (int s = 0; s < S; ++s) { raw[s] = load_raw<F>(p.w, s * p.hidden + c, lane * 8); }
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();

    // lo to shared memory, and the epilogue's normalized inputs of this lane's values, all loads
    // in flight together (columns past the call's read the last one, masked below).
    float lov[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        lov[t] = __ldcg(p.lo + static_cast<long long>(min(t, p.tokens - 1)) * L + tid);
    }
    float xn[CH];
#pragma unroll
    for (int h = 0; h < CH; ++h) {
        const int j = (lane & (NC - 1)) + NC * h;
        const int s = j / TB, t = min(j % TB, p.tokens - 1);
        const int k = s * p.hidden + c;
        xn[h] = __ldcg(p.res + static_cast<long long>(t) * K + k) * __ldcg(p.rstd + t * S + s) *
                p.gamma[k];
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) { los[t][tid] = t < p.tokens ? lov[t] : 0.0F; }
    __syncthreads();

    float acc[N];
#pragma unroll
    for (int s = 0; s < S; ++s) {
        float v[8];
        decode<F>(raw[s], lane * 8, v);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const float4 a0 = *reinterpret_cast<const float4*>(&los[t][lane * 8]);
            const float4 a1 = *reinterpret_cast<const float4*>(&los[t][lane * 8 + 4]);
            float d         = v[0] * a0.x;
            d               = fmaf(v[1], a0.y, d);
            d               = fmaf(v[2], a0.z, d);
            d               = fmaf(v[3], a0.w, d);
            d               = fmaf(v[4], a1.x, d);
            d               = fmaf(v[5], a1.y, d);
            d               = fmaf(v[6], a1.z, d);
            acc[s * TB + t] = fmaf(v[7], a1.w, d);
        }
    }
    float m = 0.0F;
#pragma unroll
    for (int h = 0; h < CH; ++h) {
        float chunk[NC];
#pragma unroll
        for (int i = 0; i < NC; ++i) { chunk[i] = acc[h * NC + i]; }
        m += xn[h] * sigmoidf_(reduce_scatter<NC>(chunk, lane));
    }
    // The stream sum: the lanes of one column differ in the value's stream bits.
#pragma unroll
    for (int o = TB; o < NC; o <<= 1) { m += __shfl_xor_sync(0xffffffffU, m, o); }
    if (lane < TB && lane < p.tokens) {
        p.out[static_cast<long long>(lane) * p.hidden + c] = __float2bfloat16(m * (1.0F / S));
    }
}

// ---------------------------------------------------------------------------------------------
// Prefill and standalone kernels.

constexpr int kNormThreads = 512;

struct EntryNormParams {
    int entry = 0, hidden = 0;
    float eps                  = 0;
    const float* res_in        = nullptr;
    const __nv_bfloat16* block = nullptr;
    const float* inj_in        = nullptr;
    float* res_out             = nullptr; // null: R' = res_in, not written
    const float* gamma         = nullptr;
    __nv_bfloat16* xn          = nullptr; // [T][S*H]
    float* rstd                = nullptr; // [T][S], may be null
};

__device__ __forceinline__ float entry_value(const EntryNormParams& p, int t, int s, int c) {
    const int K        = S * p.hidden;
    const long long at = static_cast<long long>(t) * K + s * p.hidden + c;
    if (p.entry == static_cast<int>(Qwen4HcEntry::Plain)) { return p.res_in[at]; }
    if (p.entry == static_cast<int>(Qwen4HcEntry::Widen)) { return __bfloat162float(p.block[at]); }
    const float b = __bfloat162float(p.block[static_cast<long long>(t) * p.hidden + c]);
    if (p.entry == static_cast<int>(Qwen4HcEntry::Init)) { return b; }
    return fmaf(2.0F * sigmoidf_(p.inj_in[t * S + s]), b, p.res_in[at]);
}

// One CTA a column: R' (written unless Plain), the four 1/rms, BF16 gamma * R' / rms.
__global__ void __launch_bounds__(kNormThreads) entry_norm_kernel(EntryNormParams p) {
    __shared__ float part[kNormThreads / 32][S];
    __shared__ float rstd_s[S];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int K = S * p.hidden;
    float ss[S];
#pragma unroll
    for (int s = 0; s < S; ++s) {
        ss[s] = 0.0F;
        for (int c = tid; c < p.hidden; c += kNormThreads) {
            const float r = entry_value(p, t, s, c);
            if (p.res_out != nullptr) {
                p.res_out[static_cast<long long>(t) * K + s * p.hidden + c] = r;
            }
            ss[s] = fmaf(r, r, ss[s]);
        }
        ss[s] = warp_sum(ss[s]);
        if (lane == 0) { part[warp][s] = ss[s]; }
    }
    __syncthreads();
    if (tid < S) {
        float sum = 0.0F;
        for (int w = 0; w < kNormThreads / 32; ++w) { sum += part[w][tid]; }
        rstd_s[tid] = rsqrtf(sum / static_cast<float>(p.hidden) + p.eps);
        if (p.rstd != nullptr) { p.rstd[t * S + tid] = rstd_s[tid]; }
    }
    __syncthreads();
    const float* res = p.res_out != nullptr ? p.res_out : p.res_in;
#pragma unroll
    for (int s = 0; s < S; ++s) {
        for (int c = tid; c < p.hidden; c += kNormThreads) {
            const long long at = static_cast<long long>(t) * K + s * p.hidden + c;
            p.xn[at]           = __float2bfloat16(res[at] * rstd_s[s] * p.gamma[s * p.hidden + c]);
        }
    }
}

// lo = silu(y / 4) (BF16), inject = y / 4 (FP32) from the down projection's BF16 [N, T].
__global__ void lo_inject_kernel(const __nv_bfloat16* y, int n, int tokens, __nv_bfloat16* lo,
                                 float* inject) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n) * tokens) { return; }
    const int t = static_cast<int>(idx / n), r = static_cast<int>(idx % n);
    const float v = __bfloat162float(y[idx]) * (1.0F / S);
    if (r < L) {
        lo[static_cast<long long>(t) * L + r] = __float2bfloat16(v * sigmoidf_(v));
    } else {
        inject[t * S + (r - L)] = v;
    }
}

// mixed[c, t] = 1/4 sum_s R'[sH + c, t] rstd[s, t] gamma[sH + c] sigmoid(gate[sH + c, t]).
__global__ void gate_mix_kernel(const float* res, const float* rstd, const float* gamma,
                                const __nv_bfloat16* gate, int hidden, __nv_bfloat16* out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= hidden) { return; }
    const long long base = static_cast<long long>(t) * S * hidden;
    float m              = 0.0F;
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const long long at = base + s * hidden + c;
        const float xn     = res[at] * rstd[t * S + s] * gamma[s * hidden + c];
        m                  = fmaf(xn, sigmoidf_(__bfloat162float(gate[at])), m);
    }
    out[static_cast<long long>(t) * hidden + c] = __float2bfloat16(m * (1.0F / S));
}

__global__ void combine_kernel(const float* res, const __nv_bfloat16* block, const float* inject,
                               int hidden, long long count, float* out) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) { return; }
    const long long K = static_cast<long long>(S) * hidden;
    const int t = static_cast<int>(idx / K), k = static_cast<int>(idx % K);
    const int s = k / hidden, c = k % hidden;
    const float b = __bfloat162float(block[static_cast<long long>(t) * hidden + c]);
    out[idx]      = fmaf(2.0F * sigmoidf_(inject[t * S + s]), b, res[idx]);
}

__global__ void stream_mean_kernel(const float* res, int hidden, long long count,
                                   __nv_bfloat16* out) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) { return; }
    const int t = static_cast<int>(idx / hidden), c = static_cast<int>(idx % hidden);
    const float* x = res + static_cast<long long>(t) * S * hidden + c;
    float acc      = x[0];
#pragma unroll
    for (int s = 1; s < S; ++s) { acc += x[static_cast<long long>(s) * hidden]; }
    out[idx] = __float2bfloat16(acc * (1.0F / S));
}

// ---------------------------------------------------------------------------------------------
// Host side.

Fmt weight_fmt(const Weight& w, const char* op, const char* name) {
    switch (w.qtype) {
    case QType::Q8_G32_FP16:
        need(w.layout == QuantLayout::RowSplit, op, std::string(name) + ": q8 must be RowSplit");
        return Fmt::Q8;
    case QType::BF16:
        need(w.layout == QuantLayout::Contiguous, op,
             std::string(name) + ": bf16 must be Contiguous");
        return Fmt::Bf16;
    case QType::GGML_Q4_K:
        need(w.layout == QuantLayout::GgmlBlocks, op,
             std::string(name) + ": Q4_K must be GgmlBlocks");
        return Fmt::Q4K;
    case QType::GGML_Q5_K:
        need(w.layout == QuantLayout::GgmlBlocks, op,
             std::string(name) + ": Q5_K must be GgmlBlocks");
        return Fmt::Q5K;
    case QType::GGML_Q6_K:
        need(w.layout == QuantLayout::GgmlPlanes, op,
             std::string(name) + ": Q6_K must be GgmlPlanes");
        return Fmt::Q6K;
    default:
        need(false, op, std::string(name) + ": format must be Q8_0, Q4_K, Q5_K, Q6_K or BF16");
        return Fmt::Q8;
    }
}

WRef weight_ref(const Weight& w, Fmt f) {
    WRef r;
    r.codes  = static_cast<const std::uint8_t*>(w.qdata);
    r.high   = static_cast<const std::uint8_t*>(w.qhigh);
    r.scales = static_cast<const std::uint8_t*>(w.scales);
    switch (f) {
    case Fmt::Q8:
        r.row_stride = w.padded_shape[1];
        r.blocks     = w.padded_shape[1] / 32;
        break;
    case Fmt::Bf16:
        r.row_stride = 2LL * w.k;
        break;
    case Fmt::Q4K:
        r.blocks     = w.k / 256;
        r.row_stride = 144LL * r.blocks;
        break;
    case Fmt::Q5K:
        r.blocks     = w.k / 256;
        r.row_stride = 176LL * r.blocks;
        break;
    case Fmt::Q6K:
        r.blocks     = w.k / 256;
        r.row_stride = 192LL * r.blocks;
        break;
    }
    return r;
}

int token_bucket(int tokens) {
    return tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4 : tokens <= 8 ? 8 : 16;
}

using DownFn = void (*)(DownParams);
using UpFn   = void (*)(UpParams);

template <Fmt F>
DownFn down_fn(int tb) {
    switch (tb) {
    case 1:
        return down_kernel<F, 1>;
    case 2:
        return down_kernel<F, 2>;
    case 4:
        return down_kernel<F, 4>;
    case 8:
        return down_kernel<F, 8>;
    default:
        return down_kernel<F, 16>;
    }
}

template <Fmt F>
UpFn up_fn(int tb) {
    switch (tb) {
    case 1:
        return up_kernel<F, 1>;
    case 2:
        return up_kernel<F, 2>;
    case 4:
        return up_kernel<F, 4>;
    case 8:
        return up_kernel<F, 8>;
    default:
        return up_kernel<F, 16>;
    }
}

DownFn down_kernel_for(Fmt f, int tb) {
    switch (f) {
    case Fmt::Q8:
        return down_fn<Fmt::Q8>(tb);
    case Fmt::Bf16:
        return down_fn<Fmt::Bf16>(tb);
    case Fmt::Q4K:
        return down_fn<Fmt::Q4K>(tb);
    case Fmt::Q5K:
        return down_fn<Fmt::Q5K>(tb);
    default:
        return down_fn<Fmt::Q6K>(tb);
    }
}

UpFn up_kernel_for(Fmt f, int tb) {
    switch (f) {
    case Fmt::Q8:
        return up_fn<Fmt::Q8>(tb);
    case Fmt::Bf16:
        return up_fn<Fmt::Bf16>(tb);
    case Fmt::Q4K:
        return up_fn<Fmt::Q4K>(tb);
    case Fmt::Q5K:
        return up_fn<Fmt::Q5K>(tb);
    default:
        return up_fn<Fmt::Q6K>(tb);
    }
}

std::size_t round256(std::size_t b) { return (b + 255) / 256 * 256; }

struct DecodeSizes {
    std::size_t part, ss, lo, rstd, tickets;
};

DecodeSizes decode_sizes(int hidden, int n, int tokens) {
    const int tb = token_bucket(tokens), rgs = (n + kDownRows - 1) / kDownRows;
    const int splits = S * hidden / kDownSlice;
    return {round256(sizeof(float) * rgs * splits * kDownRows * tb),
            round256(sizeof(float) * rgs * splits * tb), round256(sizeof(float) * L * tokens),
            round256(sizeof(float) * S * tokens), round256(sizeof(int) * kMaxRowGroups)};
}

struct PrefillSizes {
    std::size_t xn, y, lo, gate, rstd;
};

PrefillSizes prefill_sizes(int hidden, int n, int tokens) {
    const std::size_t K = static_cast<std::size_t>(S) * hidden;
    return {round256(2 * K * tokens), round256(2 * static_cast<std::size_t>(n) * tokens),
            round256(2 * static_cast<std::size_t>(L) * tokens), round256(2 * K * tokens),
            round256(sizeof(float) * S * tokens)};
}

constexpr std::size_t kSlack = 4096; // the arena's alignment of each carve

void check_mix(const Qwen4HcEntryInputs& entry, const Qwen4HcMixWeights& w,
               const Qwen4HcMixOutputs& out, int& hidden, int& tokens, int& inject_rows) {
    const char* op = "qwen4_hc_mix";
    need(is_bf16(out.mixed) && out.mixed.ne[2] == 1 && out.mixed.ne[3] == 1, op,
         "mixed must be a contiguous BF16 [H, T] tensor");
    hidden = out.mixed.ne[0];
    tokens = out.mixed.ne[1];
    need(hidden > 0 && hidden % kDownSlice == 0, op, "H must be a positive multiple of 512");
    need(tokens > 0, op, "T must be positive");
    const int K = S * hidden;
    need(is_f32(w.gamma) && w.gamma.numel() == K, op, "gamma must be contiguous FP32 [4H]");
    need(w.down.k == K && (w.down.n == L || w.down.n == L + S), op,
         "down must be [256 or 260, 4H]");
    need(w.up.n == K && w.up.k == L, op, "up must be [4H, 256]");
    need(w.down.qdata != nullptr && w.up.qdata != nullptr, op, "weights must be bound");
    inject_rows    = w.down.n - L;
    const auto col = [&](const Tensor& t, DType dt, int rows) {
        return t.data != nullptr && t.dtype == dt && t.is_contiguous() && t.ne[0] == rows &&
               t.ne[1] == tokens && t.ne[2] == 1 && t.ne[3] == 1;
    };
    need(col(out.residual, DType::FP32, K), op, "out.residual must be FP32 [4H, T]");
    if (inject_rows > 0) {
        need(col(out.inject, DType::FP32, S), op, "out.inject must be FP32 [4, T]");
    }
    switch (entry.kind) {
    case Qwen4HcEntry::Combine:
        need(col(entry.residual, DType::FP32, K), op, "entry.residual must be FP32 [4H, T]");
        need(col(entry.block_out, DType::BF16, hidden), op, "entry.block_out must be BF16 [H, T]");
        need(col(entry.inject, DType::FP32, S), op, "entry.inject must be FP32 [4, T]");
        need(!overlaps(entry.residual, out.residual), op,
             "out.residual must not overlap entry.residual");
        if (inject_rows > 0) {
            need(!overlaps(entry.inject, out.inject), op,
                 "out.inject must not overlap entry.inject");
        }
        break;
    case Qwen4HcEntry::Init:
        need(col(entry.block_out, DType::BF16, hidden), op, "entry.block_out must be BF16 [H, T]");
        break;
    case Qwen4HcEntry::Widen:
        need(col(entry.block_out, DType::BF16, K), op, "entry.block_out must be BF16 [4H, T]");
        need(!overlaps(entry.block_out, out.residual), op,
             "out.residual must not overlap entry.block_out");
        break;
    case Qwen4HcEntry::Plain:
        need(col(entry.residual, DType::FP32, K) && entry.residual.data == out.residual.data, op,
             "Plain: entry.residual must be FP32 [4H, T] and equal out.residual");
        break;
    }
}

} // namespace

std::size_t qwen4_hc_mix_workspace_bytes(std::int32_t hidden, const Weight& down, const Weight& up,
                                         LinearPolicy policy, std::int32_t max_tokens) {
    need(hidden > 0 && hidden % kDownSlice == 0 && max_tokens > 0, "qwen4_hc_mix_workspace_bytes",
         "H must be a positive multiple of 512 and max_tokens positive");
    const int n = down.n;
    // Every decode carve grows with T, so the widest fused call bounds them.
    const DecodeSizes d =
        decode_sizes(hidden, n, std::min<int>(max_tokens, kQwen4HcFusedMaxTokens));
    std::size_t bytes = d.part + d.ss + d.lo + d.rstd + d.tickets + kSlack;
    if (max_tokens > kQwen4HcFusedMaxTokens) {
        const PrefillSizes p = prefill_sizes(hidden, n, max_tokens);
        const std::size_t lin =
            std::max(linear_workspace_capacity_bytes(down.qtype, down.n, down.k, policy,
                                                     kQwen4HcFusedMaxTokens + 1, max_tokens),
                     linear_workspace_capacity_bytes(up.qtype, up.n, up.k, policy,
                                                     kQwen4HcFusedMaxTokens + 1, max_tokens));
        bytes = std::max(bytes, p.xn + p.y + p.lo + p.gate + p.rstd + lin + kSlack);
    }
    return bytes;
}

void qwen4_hc_mix(const Qwen4HcEntryInputs& entry, const Qwen4HcMixWeights& weights, float eps,
                  LinearPolicy policy, Qwen4HcMixOutputs& out, WorkspaceArena& workspace,
                  cudaStream_t stream) {
    int hidden = 0, tokens = 0, inject_rows = 0;
    check_mix(entry, weights, out, hidden, tokens, inject_rows);
    const Fmt fd       = weight_fmt(weights.down, "qwen4_hc_mix", "down");
    const Fmt fu       = weight_fmt(weights.up, "qwen4_hc_mix", "up");
    const int K        = S * hidden;
    const bool plain   = entry.kind == Qwen4HcEntry::Plain;
    auto* res_out      = plain ? nullptr : static_cast<float*>(out.residual.data);
    const auto* res_in = static_cast<const float*>(entry.residual.data);
    const auto* block  = static_cast<const __nv_bfloat16*>(entry.block_out.data);
    const auto* inj_in = static_cast<const float*>(entry.inject.data);
    const auto* gamma  = static_cast<const float*>(weights.gamma.data);
    auto scope         = workspace.scope();

    if (tokens <= kQwen4HcFusedMaxTokens) {
        const DecodeSizes z = decode_sizes(hidden, weights.down.n, tokens);
        const int tb        = token_bucket(tokens);
        const int rgs       = (weights.down.n + kDownRows - 1) / kDownRows;
        const int splits    = K / kDownSlice;
        DownParams d;
        d.w       = weight_ref(weights.down, fd);
        d.n       = weights.down.n;
        d.hidden  = hidden;
        d.tokens  = tokens;
        d.eps     = eps;
        d.entry   = static_cast<int>(entry.kind);
        d.res_in  = res_in;
        d.block   = block;
        d.inj_in  = inj_in;
        d.res_out = res_out;
        d.gamma   = gamma;
        d.part    = static_cast<float*>(workspace.alloc_bytes(z.part).data);
        d.ss_part = static_cast<float*>(workspace.alloc_bytes(z.ss).data);
        d.lo      = static_cast<float*>(workspace.alloc_bytes(z.lo).data);
        d.rstd    = static_cast<float*>(workspace.alloc_bytes(z.rstd).data);
        d.inject  = inject_rows > 0 ? static_cast<float*>(out.inject.data) : nullptr;
        if (int* page = workspace.ticket_page(); page != nullptr) {
            d.tickets = page + arena_tickets::kQwen4Hc;
        } else {
            d.tickets = static_cast<int*>(workspace.alloc_bytes(z.tickets).data);
            CUDA_CHECK(cudaMemsetAsync(d.tickets, 0, z.tickets, stream));
        }
        CUDA_CHECK(pdl::launch_dependent({dim3(rgs, splits), dim3(kThreads), 0, stream},
                                         down_kernel_for(fd, tb), d));
        UpParams u;
        u.w      = weight_ref(weights.up, fu);
        u.hidden = hidden;
        u.tokens = tokens;
        u.lo     = d.lo;
        u.rstd   = d.rstd;
        u.res    = static_cast<const float*>(out.residual.data);
        u.gamma  = gamma;
        u.out    = static_cast<__nv_bfloat16*>(out.mixed.data);
        CUDA_CHECK(pdl::launch_dependent({dim3(hidden / kUpChannels), dim3(kThreads), 0, stream},
                                         up_kernel_for(fu, tb), u));
        return;
    }

    const PrefillSizes z = prefill_sizes(hidden, weights.down.n, tokens);
    Tensor xn            = workspace.alloc(DType::BF16, {K, tokens});
    Tensor y             = workspace.alloc(DType::BF16, {weights.down.n, tokens});
    Tensor lo            = workspace.alloc(DType::BF16, {L, tokens});
    Tensor gate          = workspace.alloc(DType::BF16, {K, tokens});
    auto* rstd           = static_cast<float*>(workspace.alloc_bytes(z.rstd).data);
    EntryNormParams e;
    e.entry   = static_cast<int>(entry.kind);
    e.hidden  = hidden;
    e.eps     = eps;
    e.res_in  = res_in;
    e.block   = block;
    e.inj_in  = inj_in;
    e.res_out = res_out;
    e.gamma   = gamma;
    e.xn      = static_cast<__nv_bfloat16*>(xn.data);
    e.rstd    = rstd;
    entry_norm_kernel<<<tokens, kNormThreads, 0, stream>>>(e);
    CUDA_CHECK(cudaGetLastError());
    linear(xn, weights.down, y, policy, workspace, stream);
    const long long ny = static_cast<long long>(weights.down.n) * tokens;
    lo_inject_kernel<<<static_cast<unsigned>((ny + 255) / 256), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(y.data), weights.down.n, tokens,
        static_cast<__nv_bfloat16*>(lo.data),
        inject_rows > 0 ? static_cast<float*>(out.inject.data) : nullptr);
    CUDA_CHECK(cudaGetLastError());
    linear(lo, weights.up, gate, policy, workspace, stream);
    gate_mix_kernel<<<dim3((hidden + 255) / 256, tokens), 256, 0, stream>>>(
        static_cast<const float*>(out.residual.data), rstd, gamma,
        static_cast<const __nv_bfloat16*>(gate.data), hidden,
        static_cast<__nv_bfloat16*>(out.mixed.data));
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_hc_combine(const Tensor& residual, const Tensor& block_out, const Tensor& inject,
                      Tensor& out, cudaStream_t stream) {
    const char* op = "qwen4_hc_combine";
    need(is_bf16(block_out) && block_out.ne[2] == 1 && block_out.ne[3] == 1, op,
         "block_out must be BF16 [H, T]");
    const int hidden = block_out.ne[0], tokens = block_out.ne[1];
    const long long count = static_cast<long long>(S) * hidden * tokens;
    need(is_f32(residual) && residual.numel() == count, op, "residual must be FP32 [4H, T]");
    need(is_f32(out) && out.numel() == count, op, "out must be FP32 [4H, T]");
    need(out.data == residual.data || !overlaps(out, residual), op,
         "out must alias residual exactly or not at all");
    need(is_f32(inject) && inject.numel() == static_cast<long long>(S) * tokens, op,
         "inject must be FP32 [4, T]");
    combine_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
        static_cast<const float*>(residual.data), static_cast<const __nv_bfloat16*>(block_out.data),
        static_cast<const float*>(inject.data), hidden, count, static_cast<float*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_hc_stream_mean(const Tensor& residual, Tensor& out, cudaStream_t stream) {
    const char* op = "qwen4_hc_stream_mean";
    need(is_bf16(out) && out.ne[2] == 1 && out.ne[3] == 1, op, "out must be BF16 [H, T]");
    const int hidden = out.ne[0], tokens = out.ne[1];
    need(is_f32(residual) && residual.numel() == static_cast<long long>(S) * hidden * tokens, op,
         "residual must be FP32 [4H, T]");
    const long long count = static_cast<long long>(hidden) * tokens;
    stream_mean_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
        static_cast<const float*>(residual.data), hidden, count,
        static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_hc_group_rmsnorm(const Tensor& residual, const Tensor& weight, float eps, Tensor& out,
                            cudaStream_t stream) {
    const char* op = "qwen4_hc_group_rmsnorm";
    need(is_bf16(out) && out.ne[2] == 1 && out.ne[3] == 1 && out.ne[0] % (S * kDownSlice) == 0, op,
         "out must be BF16 [4H, T], H a multiple of 512");
    const int K = out.ne[0], tokens = out.ne[1];
    need(is_f32(residual) && residual.numel() == static_cast<long long>(K) * tokens, op,
         "residual must be FP32 [4H, T]");
    need(is_f32(weight) && weight.numel() == K, op, "weight must be FP32 [4H]");
    EntryNormParams e;
    e.entry  = static_cast<int>(Qwen4HcEntry::Plain);
    e.hidden = K / S;
    e.eps    = eps;
    e.res_in = static_cast<const float*>(residual.data);
    e.gamma  = static_cast<const float*>(weight.data);
    e.xn     = static_cast<__nv_bfloat16*>(out.data);
    entry_norm_kernel<<<tokens, kNormThreads, 0, stream>>>(e);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops
