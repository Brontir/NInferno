// ninferno::ops - the Qwen4 hyper-connection Ops (contracts in ninferno/ops/qwen4_hc.h).
//
// Three forms (qwen4_hc_form). The fused one, for rank 256 with the inject rows merged into down:
//   down_kernel  a CTA = 20 rows of the down weight x one 512-value slice of K (one stream's
//                quarter at H 2048): 13 x 16 = 208 CTAs. It issues its weight loads first, then
//                applies the entry update to its slice of R (row group 0 writes R'), sums the
//                slice's squares, stages gamma * R' in shared memory and takes its rows' partial
//                dots. The slices' partials and squares go to the workspace; the last CTA of the
//                row group (a ticket) sums them in a fixed order, scaling each slice by its
//                stream's 1/rms: y = 1/4 sum_s rstd_s sum_{k in s} down[n,k] gamma[k] R'[k].
//   up_kernel    a CTA = 8 channels, a warp = one channel's 4 rows (s*H + c): 256 CTAs. The gate
//                rows' dots, then mixed[c] = 1/4 sum_s R'[sH+c] rstd_s gamma[sH+c] sigmoid(gate).
// Each weight byte is read once for up to 16 columns; weights are decoded 8 values a lane-step. A
// wider call runs passes of 16 side by side, on tensor cores tiles cut for it (down_wide_kernel):
// the sums keep their order and their FP32, so a column has the same bytes at every width.
//
// The tiles' (int8_mix.cu) cuts the work the same way and multiplies in int8, BF16 weights in BF16.
//
// The unfused one: entry_norm_kernel (R', 1/rms, BF16 xn), linear(down), lo_inject_kernel,
// linear(up), gate_mix_kernel.
#include "ninferno/ops/qwen4_hc.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/qwen4_hc/int8_mix.h"
#include "ops/qwen4_hc/qwen4_hc_forms.h"
#include "ops/qwen4_hc/weights.cuh"

#include "core/device.h" // CUDA_CHECK
#include "core/device_class.h"
#include "core/pdl.cuh"
#include "core/per_device.h"
#include "ops/common/mma.cuh"

#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <utility>
#include <cstdint>
#include <type_traits>
#include <stdexcept>
#include <string>

namespace ninferno::ops {
namespace {

using namespace hc;
using detail::Qwen4HcForm;

void need(bool ok, const char* op, const std::string& what) {
    if (!ok) { throw std::invalid_argument(std::string(op) + ": " + what); }
}

bool is_f32(const Tensor& t) {
    return t.data != nullptr && t.dtype == DType::FP32 && t.is_contiguous();
}

bool is_bf16(const Tensor& t) {
    return t.data != nullptr && t.dtype == DType::BF16 && t.is_contiguous();
}

// 1 / (1 + exp(-x)), below 2^-120 that instead. The quotient is the division's fast path alone, an
// approximate reciprocal and a Newton step, which rounds correctly up to there. Its slow path is a
// function call, and a kernel with one keeps few registers across its loops and spills the rest.
__device__ __forceinline__ float sigmoidf_(float x) {
    constexpr float kMost = 0x1p120F;
    const float sum = 1.0F + expf(-x), d = sum > kMost ? kMost : sum; // a NaN stays one
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return fmaf(r, fmaf(-d, r, 1.0F), r);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffffU, v, o); }
    return v;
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

// The CTAs of the two kernels an SM is to hold (__launch_bounds__), as many as their registers
// allow without a spill: a launch of 208 or 256 CTAs then takes one wave of a board of 64 SMs or
// more, or two, and not one or two more for a few registers. At one column they need no asking.
template <Fmt F, int TB>
constexpr int kDownResident = [] {
    if (TB == 1) { return 1; }
    if (TB == 2) { return F == Fmt::Q5K || F == Fmt::Q6K ? 3 : 4; }
    if (TB == 4) { return F == Fmt::Q8 ? 4 : 3; }
    return 2;
}();
template <Fmt F, int TB>
constexpr int kUpResident = [] {
    const bool unpacks = F == Fmt::Q4K || F == Fmt::Q5K;
    if (TB == 1) { return 1; }
    if (TB <= 4) { return unpacks && TB == 4 ? 3 : 4; }
    return unpacks && TB == 16 ? 1 : 2;
}();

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
    float* lo_sums             = nullptr; // [T][8], a wide call's: of each 32 values of lo
    float* inject              = nullptr; // [T][4]
    float* rstd                = nullptr; // [T][4]

    // The CTA's pass (grid z) of a call: its columns, with partials and tickets of its own.
    template <int TB>
    __device__ __forceinline__ DownParams pass(int rows) const {
        DownParams p = *this;
        if constexpr (TB >= kQwen4HcFusedMaxTokens) {
            const long long z = blockIdx.z, first = z * TB, K = S * hidden;
            const long long slices = z * gridDim.x * gridDim.y;
            p.tokens               = min(tokens - static_cast<int>(first), TB);
            p.res_in += first * K;
            p.block += first * (entry == static_cast<int>(Qwen4HcEntry::Widen) ? K : hidden);
            p.inj_in += first * S;
            if (res_out != nullptr) { p.res_out += first * K; }
            p.part += slices * rows * TB;
            p.ss_part += slices * TB;
            p.tickets += z * kMaxRowGroups;
            p.lo += first * L;
            p.inject += first * S;
            p.rstd += first * S;
        }
        return p;
    }
};

// Sums N values (a power of two <= 32) over the warp: lane l returns the sum of v[l >> kOwner<N>]
// (recursive halving: N - 1 shuffles, then log2(32 / N) for the rest). The lanes are added in one
// order whatever N, the warp's halves first, so a column's sum does not follow the call's width.
template <int N>
constexpr int kOwner = N == 1    ? 5
                       : N == 2  ? 4
                       : N == 4  ? 3
                       : N == 8  ? 2
                       : N == 16 ? 1
                                 : 0;

// One halving: C values become C / 2, over lanes 16 N / C apart. A function of constants, not a
// pass of a loop: an inner loop whose length the outer one changes is unrolled too late for the
// values to leave local memory.
template <int C, int O, int N>
__device__ __forceinline__ void reduce_halves(float (&v)[N], int lane) {
    if constexpr (C > 1) {
        const bool upper = (lane & O) != 0;
#pragma unroll
        for (int i = 0; i < C / 2; ++i) {
            const float low = v[i], high = v[i + C / 2];
            v[i] = (upper ? high : low) + __shfl_xor_sync(0xffffffffU, upper ? low : high, O);
        }
        reduce_halves<C / 2, O / 2>(v, lane);
    }
}

template <int N>
__device__ __forceinline__ float reduce_scatter(float (&v)[N], int lane) {
    reduce_halves<N, 16>(v, lane);
#pragma unroll
    for (int o = 16 / N; o > 0; o >>= 1) { v[0] += __shfl_xor_sync(0xffffffffU, v[0], o); }
    return v[0];
}

// reduce_scatter by the loop, for the tensor-core kernel: its values leave local memory there but
// at sixteen columns, and the recursion's code is 1 to 3 % slower on an RTX 4070 Ti at five to
// eight.
template <int N>
__device__ __forceinline__ float reduce_scatter_loop(float (&v)[N], int lane) {
#pragma unroll
    for (int c = N, o = 16; c > 1; c >>= 1, o >>= 1) {
        const bool upper = (lane & o) != 0;
#pragma unroll
        for (int i = 0; i < c / 2; ++i) {
            const float send = upper ? v[i] : v[i + c / 2];
            const float keep = upper ? v[i + c / 2] : v[i];
            v[i]             = keep + __shfl_xor_sync(0xffffffffU, send, o);
        }
    }
#pragma unroll
    for (int o = 16 / N; o > 0; o >>= 1) { v[0] += __shfl_xor_sync(0xffffffffU, v[0], o); }
    return v[0];
}

// Whether the lane is the one that stores its reduce_scatter<N> value.
template <int N>
__device__ __forceinline__ bool stores(int lane) {
    return (lane & ((1 << kOwner<N>)-1)) == 0;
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
__global__ void __launch_bounds__(kThreads, kDownResident<F, TB>) down_kernel(DownParams call) {
    const DownParams p = call.pass<TB>(kDownRows);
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
        if (stores<TB>(lane)) { warp_ss[warp][lane >> kOwner<TB>] = v; }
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
        if (stores<TB>(lane)) { red[rr][half][lane >> kOwner<TB>] = sum; }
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
    const float* lo      = nullptr;
    const float* lo_sums = nullptr; // [T][L / 32], a wide call's: of each 32 values of lo
    const float* rstd    = nullptr;
    const float* res     = nullptr;
    const float* gamma   = nullptr;
    __nv_bfloat16* out   = nullptr;

    template <int TB>
    __device__ __forceinline__ UpParams pass() const { // DownParams::pass
        UpParams p = *this;
        if constexpr (TB >= kQwen4HcFusedMaxTokens) {
            const long long first = static_cast<long long>(blockIdx.z) * TB;
            p.tokens              = min(tokens - static_cast<int>(first), TB);
            p.lo += first * L;
            p.rstd += first * S;
            p.res += first * S * hidden;
            p.out += first * hidden;
        }
        return p;
    }
};

// A warp a channel c: value j = s * TB + t of the warp is gate row s * H + c at column t. Of the
// N = 4 TB values a lane ends up with (lane >> kOwner<NC>) + NC h, h < N / NC: the lanes' two upper
// bits are the stream's, or with 16 columns the upper one and h.
template <Fmt F, int TB>
__global__ void __launch_bounds__(kThreads, kUpResident<F, TB>) up_kernel(UpParams call) {
    const UpParams p = call.pass<TB>();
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
        const int j = (lane >> kOwner<NC>)+NC * h;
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
    // The streams' sum in one order at any width: (0 + 1) + (2 + 3).
    float m = 0.0F;
#pragma unroll
    for (int h = 0; h < CH; ++h) {
        float chunk[NC];
#pragma unroll
        for (int i = 0; i < NC; ++i) { chunk[i] = acc[h * NC + i]; }
        float pair = xn[h] * sigmoidf_(reduce_scatter<NC>(chunk, lane));
        pair += __shfl_xor_sync(0xffffffffU, pair, CH == 1 ? 8 : 16);
        m = h == 0 ? pair : m + pair;
    }
    if constexpr (CH == 1) { m += __shfl_xor_sync(0xffffffffU, m, 16); }
    const int t = lane >> kOwner<NC>;
    if (stores<NC>(lane) && t < TB && t < p.tokens) {
        p.out[static_cast<long long>(t) * p.hidden + c] = __float2bfloat16(m * (1.0F / S));
    }
}

// ---------------------------------------------------------------------------------------------
// Tensor-core forms (sm_80 on): the same two kernels with the products on mma.sync m16n8k16 BF16
// (FP32 accumulation). The weight's integer codes (or BF16 words) are exact BF16 operands; each
// scale multiplies its MMA's FP32 result. The activation is split into hi + lo BF16 halves (two
// MMAs), so it is represented to 2^-16 relative. A warp's MMA pair covers a 32-value chunk of K:
// lane (g, q) = (lane / 4, lane % 4) feeds logical K values c + 16 h + 4 q .. + 3 of MMA h to the
// physical slots 2q, 2q + 1, 2q + 8, 2q + 9 (A and B permuted alike, so the product is the
// chunk's dot). Every product is one MMA instruction a 16 x 8 x 16 block: the decode of a weight,
// not the columns, sets the instruction count, so T 1-16 cost alike.

namespace cg = cooperative_groups;

template <Fmt F>
struct MHead {}; // per row and superblock (ggml formats)

template <>
struct MHead<Fmt::Q4K> {
    uint4 head;
};

template <>
struct MHead<Fmt::Q5K> {
    uint4 head;
};

template <>
struct MHead<Fmt::Q6K> {
    unsigned d;
};

template <Fmt F>
struct MChunk;

template <>
struct MChunk<Fmt::Q8> {
    unsigned q[2];
    unsigned s;
};

template <>
struct MChunk<Fmt::Bf16> {
    uint2 v[2];
};

template <>
struct MChunk<Fmt::Q4K> {
    unsigned q[2];
};

template <>
struct MChunk<Fmt::Q5K> {
    unsigned q[2], h[2];
};

template <>
struct MChunk<Fmt::Q6K> {
    unsigned ql[2], qh[2], sc;
};

template <Fmt F>
__device__ __forceinline__ MHead<F> load_mhead(const WRef& w, int row, int k) {
    MHead<F> r{};
    if constexpr (F == Fmt::Q4K || F == Fmt::Q5K) {
        constexpr int bb = F == Fmt::Q4K ? 144 : 176;
        r.head =
            __ldg(reinterpret_cast<const uint4*>(w.codes + row * w.row_stride + (k >> 8) * bb));
    } else if constexpr (F == Fmt::Q6K) {
        r.d = __ldg(reinterpret_cast<const unsigned short*>(w.scales) +
                    static_cast<long long>(row) * w.blocks + (k >> 8));
    }
    return r;
}

// The chunk of 32 K values at kc (a multiple of 32) of one row, lane quad position q.
template <Fmt F>
__device__ __forceinline__ MChunk<F> load_mchunk(const WRef& w, int row, int kc, int q) {
    MChunk<F> r{};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int k = kc + 16 * h + 4 * q;
        if constexpr (F == Fmt::Q8) {
            r.q[h] = __ldg(reinterpret_cast<const unsigned*>(w.codes + row * w.row_stride + k));
        } else if constexpr (F == Fmt::Bf16) {
            r.v[h] = __ldg(reinterpret_cast<const uint2*>(w.codes + row * w.row_stride + 2LL * k));
        } else if constexpr (F == Fmt::Q4K || F == Fmt::Q5K) {
            constexpr int bb      = F == Fmt::Q4K ? 144 : 176;
            constexpr int qoff    = F == Fmt::Q4K ? 16 : 48;
            const std::uint8_t* b = w.codes + row * w.row_stride + (kc >> 8) * bb;
            const int sb = (kc & 255) >> 5, l = 16 * h + 4 * q;
            r.q[h] = __ldg(reinterpret_cast<const unsigned*>(b + qoff + (sb >> 1) * 32 + l));
            if constexpr (F == Fmt::Q5K) {
                r.h[h] = __ldg(reinterpret_cast<const unsigned*>(b + 16 + l));
            }
        } else {
            const long long blk   = static_cast<long long>(row) * w.blocks + (kc >> 8);
            const std::uint8_t* c = w.codes + blk * 192;
            const int p = kc & 255, half = p >> 7, qq = (p & 127) >> 5, l = 16 * h + 4 * q;
            r.ql[h] = __ldg(reinterpret_cast<const unsigned*>(c + 64 * half + 32 * (qq & 1) + l));
            r.qh[h] = __ldg(reinterpret_cast<const unsigned*>(c + 128 + 32 * half + l));
        }
    }
    if constexpr (F == Fmt::Q8) {
        r.s = __ldg(reinterpret_cast<const unsigned short*>(w.scales) +
                    static_cast<long long>(row) * w.blocks + (kc >> 5));
    } else if constexpr (F == Fmt::Q6K) {
        const long long blk = static_cast<long long>(row) * w.blocks + (kc >> 8);
        const int p         = kc & 255;
        r.sc = __ldg(reinterpret_cast<const unsigned short*>(w.high + blk * 16 + 8 * (p >> 7) +
                                                             2 * ((p & 127) >> 5)));
    }
    return r;
}

__device__ __forceinline__ unsigned bf16_pair(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&v);
}

// MMA h's A words of a row (values 0, 1 and 2, 3 of the lane's four), its scale and min.
template <Fmt F, bool Packed = false>
__device__ __forceinline__ void moperands(const MHead<F>& hd, const MChunk<F>& ck, int kc, int h,
                                          unsigned& w01, unsigned& w23, float& scale, float& minv) {
    minv = 0.0F;
    if constexpr (F == Fmt::Q8) {
        const unsigned q = ck.q[h];
        const auto b     = [&](int j) {
            return static_cast<float>(static_cast<signed char>((q >> (8 * j)) & 0xffU));
        };
        w01   = bf16_pair(b(0), b(1));
        w23   = bf16_pair(b(2), b(3));
        scale = half_word(ck.s);
    } else if constexpr (F == Fmt::Bf16) {
        w01   = ck.v[h].x;
        w23   = ck.v[h].y;
        scale = 1.0F;
    } else if constexpr (F == Fmt::Q4K || F == Fmt::Q5K) {
        const int sb = (kc & 255) >> 5, shift = (sb & 1) * 4;
        float sc, m;
        kq_scale_min(hd.head, sb, sc, m);
        const auto code = [&](int j) {
            unsigned c = ((ck.q[h] >> (8 * j)) >> shift) & 0xfU;
            if constexpr (F == Fmt::Q5K) { c |= (((ck.h[h] >> (8 * j)) >> sb) & 1U) << 4; }
            return static_cast<float>(c);
        };
        w01   = bf16_pair(code(0), code(1));
        w23   = bf16_pair(code(2), code(3));
        scale = half_word(hd.head.x) * sc;
        minv  = half_word(hd.head.x >> 16) * m;
    } else {
        const int qq = ((kc & 255) & 127) >> 5;
        if constexpr (Packed) {
            unsigned v = (ck.ql[h] >> (qq >= 2 ? 4 : 0)) & 0x0f0f0f0fU;
            v |= ((ck.qh[h] >> (2 * qq)) & 0x03030303U) << 4;
            // Each code next to 0x43 gives an exact BF16 128 + code.
            // Subtract 160 for the signed value, including +0 at code 32.
            const auto pair = [](unsigned a) {
                unsigned z;
                asm("fma.rn.bf16x2 %0, %1, %2, %3;"
                    : "=r"(z)
                    : "r"(a), "r"(0x3f803f80U), "r"(0xc320c320U));
                return z;
            };
            w01 = pair(__byte_perm(v, 0x43, 0x4140));
            w23 = pair(__byte_perm(v, 0x43, 0x4342));
        } else {
            const auto code = [&](int j) {
                const unsigned l  = (ck.ql[h] >> (8 * j)) & 0xffU;
                const unsigned lo = (qq >= 2 ? l >> 4 : l) & 0xfU;
                const unsigned hi = ((ck.qh[h] >> (8 * j)) >> (2 * qq)) & 3U;
                return static_cast<float>(static_cast<int>(lo | (hi << 4)) - 32);
            };
            w01 = bf16_pair(code(0), code(1));
            w23 = bf16_pair(code(2), code(3));
        }
        scale = half_word(hd.d) *
                static_cast<float>(static_cast<signed char>((ck.sc >> (8 * h)) & 0xffU));
    }
}

__host__ __device__ constexpr bool has_min(Fmt f) { return f == Fmt::Q4K || f == Fmt::Q5K; }

__host__ __device__ constexpr bool split_scale(Fmt f) {
    return f == Fmt::Q6K;
} // a scale per 16 values

// One chunk's contribution of rows g and g + 8 to the lane's accumulators acc[nt][4] (C layout),
// the activation at act (BF16 hi plane, lo plane `plane` elements later), row pitch `pitch`
// elements, the chunk at column kl; asum: the chunk's activation sums by column (min formats).
// A chunk's A words of rows g and g + 8 (MMA layout), their scales and mins, decoded once.
struct MDec {
    unsigned a[2][4];
    float sa[2], sb[2], ma, mb;
};

template <Fmt F, bool Packed = false>
__device__ __forceinline__ MDec mdecode(const MHead<F>& ha, const MHead<F>& hb, const MChunk<F>& ca,
                                        const MChunk<F>& cb, int kc) {
    MDec d;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        moperands<F, Packed>(ha, ca, kc, h, d.a[h][0], d.a[h][2], d.sa[h], d.ma);
        moperands<F, Packed>(hb, cb, kc, h, d.a[h][1], d.a[h][3], d.sb[h], d.mb);
    }
    return d;
}

// One decoded chunk's contribution to the lane's accumulators acc[nt][4] (C layout): the
// activation at act (BF16 hi plane, the lo plane `plane` elements later), row pitch `pitch`
// elements, the chunk at column kl; asum: the chunk's activation sums by column (min formats).
template <Fmt F, int NT>
__device__ __forceinline__ void mma_chunk(const MDec& d, const __nv_bfloat16* act, int pitch,
                                          int plane, int kl, const float* asum, int asum_pitch,
                                          int lane, float (&acc)[NT][4]) {
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const __nv_bfloat16* row = act + (nt * 8 + g) * pitch + kl + 4 * q;
        float c[2][4]            = {};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint2 bh = *reinterpret_cast<const uint2*>(row + 16 * h);
            const uint2 bl = *reinterpret_cast<const uint2*>(row + plane + 16 * h);
            float* cc      = c[split_scale(F) ? h : 0];
            mma_bf16_full_range(cc[0], cc[1], cc[2], cc[3], d.a[h][0], d.a[h][1], d.a[h][2],
                                d.a[h][3], bh.x, bh.y);
            mma_bf16_full_range(cc[0], cc[1], cc[2], cc[3], d.a[h][0], d.a[h][1], d.a[h][2],
                                d.a[h][3], bl.x, bl.y);
        }
#pragma unroll
        for (int h = 0; h < (split_scale(F) ? 2 : 1); ++h) {
            acc[nt][0] = fmaf(d.sa[h], c[h][0], acc[nt][0]);
            acc[nt][1] = fmaf(d.sa[h], c[h][1], acc[nt][1]);
            acc[nt][2] = fmaf(d.sb[h], c[h][2], acc[nt][2]);
            acc[nt][3] = fmaf(d.sb[h], c[h][3], acc[nt][3]);
        }
        if constexpr (has_min(F)) {
            const float s0 = asum[(nt * 8 + 2 * q) * asum_pitch];
            const float s1 = asum[(nt * 8 + 2 * q + 1) * asum_pitch];
            acc[nt][0] -= d.ma * s0;
            acc[nt][1] -= d.ma * s1;
            acc[nt][2] -= d.mb * s0;
            acc[nt][3] -= d.mb * s1;
        }
    }
}

// The values 2 pair, 2 pair + 1 of a column's staged slice: hi + lo BF16.
template <int NB, int Pitch>
__device__ __forceinline__ void split_pair(__nv_bfloat16 (&act)[2][NB][Pitch], int t, int pair,
                                           float2 a) {
    const float hx                                     = __bfloat162float(__float2bfloat16(a.x));
    const float hy                                     = __bfloat162float(__float2bfloat16(a.y));
    *reinterpret_cast<unsigned*>(&act[0][t][2 * pair]) = bf16_pair(hx, hy);
    *reinterpret_cast<unsigned*>(&act[1][t][2 * pair]) = bf16_pair(a.x - hx, a.y - hy);
}

// split_pair, and for the formats with mins the sum of each 32-value chunk, whose sixteen pairs are
// half a warp's lanes.
template <Fmt F, int NB, int Pitch, int Chunks>
__device__ __forceinline__ void stage_pair(__nv_bfloat16 (&act)[2][NB][Pitch],
                                           float (&sums)[NB][Chunks], int t, int pair, float2 a) {
    split_pair(act, t, pair, a);
    if constexpr (has_min(F)) {
        float s = a.x + a.y;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) { s += __shfl_xor_sync(0xffffffffU, s, o); }
        if ((pair & 15) == 0) { sums[t][pair >> 4] = s; }
    }
}

// Resident CTAs an SM the tensor-core kernels are compiled for. Without an early start (sm_80-89)
// the grids run cold, so occupancy is what keeps the weight loads in flight: 4 down CTAs (64
// registers) and 8 up CTAs an SM, for the 8-column instantiations (the 16-column ones spill under
// that cap: 61 -> 77 us a mix at T 16 on an RTX 3060). With one (sm_90 on) the default bounds.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
constexpr int kDownMinBlocks = 4, kUpMinBlocks = 8;
#else
constexpr int kDownMinBlocks = 1, kUpMinBlocks = 1;
#endif

constexpr int kMRows    = 32;  // down rows a CTA (two m16 tiles)
constexpr int kMSlice   = 512; // down K values a CTA
constexpr int kMPitch   = kMSlice + 16;
constexpr int kMChunks  = kMSlice / 32;
constexpr int kMCluster = 16; // the slices of a row group at H 2048: one cluster

// The down projection on tensor cores. A CTA: 32 rows x one 512-value K slice, 8 warps (warp w:
// m tile w & 1, chunks 4 (w >> 1) .. + 3). Cluster: the row group's 16 slices reduce through
// distributed shared memory (rank j sums rows 2j, 2j + 1); else the last-CTA ticket.
template <Fmt F, int TB, bool kCluster, bool Ticket = false>
__global__ void __launch_bounds__(kThreads, TB > 8 ? 1 : (Ticket ? 3 : kDownMinBlocks))
    down_mma_kernel(DownParams p) {
    constexpr bool Paired = Ticket && TB == 16;
    constexpr bool Short  = Ticket && TB <= 8;
    static_assert(!Short || (F == Fmt::Q8 && !kCluster && kMRows * TB <= kThreads));
    constexpr int NT = TB > 8 ? 2 : 1, NB = 8 * NT;
    __shared__ __align__(16) __nv_bfloat16 act[2][NB][kMPitch];
    __shared__ float asum[NB][kMChunks];
    __shared__ __align__(Paired ? 16 : 4) float red[4][kMRows][NB];
    __shared__ float part_s[kMRows][NB];
    __shared__ float ss_s[NB];
    __shared__ float warp_ss[kThreads / 32][TB];
    __shared__ float rstd_s[S][TB];
    __shared__ int last;
    const int rg = blockIdx.x, split = blockIdx.y, splits = gridDim.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, q = lane & 3;
    const int k_base = split * kMSlice;
    const int row0   = rg * kMRows;
    const int K      = S * p.hidden;
    const int mt = warp & 1, kq = warp >> 1;
    const int ra = min(row0 + mt * 16 + g, p.n - 1), rb = min(row0 + mt * 16 + g + 8, p.n - 1);

    const MHead<F> ha = load_mhead<F>(p.w, ra, k_base + kq * 128);
    const MHead<F> hb = load_mhead<F>(p.w, rb, k_base + kq * 128);
    MChunk<F> ca[4], cb[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        ca[i] = load_mchunk<F>(p.w, ra, k_base + (kq * 4 + i) * 32, q);
        cb[i] = load_mchunk<F>(p.w, rb, k_base + (kq * 4 + i) * 32, q);
    }
    pdl::trigger_dependents();
    // The weight fragments decoded under the previous kernel's tail, then the wait.
#if NINFERNO_HAS_PDL
    MDec dec[4];
#    pragma unroll
    for (int i = 0; i < 4; ++i) {
        dec[i] = mdecode<F>(ha, hb, ca[i], cb[i], k_base + (kq * 4 + i) * 32);
    }
#endif
    pdl::wait_for_dependencies();

    // The entry update of the slice (two values a thread), squares, gamma * R' split hi / lo.
    const int stream = k_base / p.hidden;
    const int k      = k_base + 2 * tid;
    const float2 gm  = *reinterpret_cast<const float2*>(p.gamma + k);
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
    for (int t = 0; t < NB; ++t) {
        float2 a = make_float2(0.0F, 0.0F);
        if (t < TB) {
            const int tc   = t < TB ? t : 0;
            const bool on  = t < p.tokens;
            const float2 v = r[tc];
            if (on && p.res_out != nullptr && rg == 0) {
                *reinterpret_cast<float2*>(p.res_out + static_cast<long long>(t) * K + k) = v;
            }
            ss[tc] = on ? fmaf(v.x, v.x, v.y * v.y) : 0.0F;
            if (on) { a = make_float2(v.x * gm.x, v.y * gm.y); }
        }
        stage_pair<F>(act, asum, t, tid, a);
    }
    {
        const float v = reduce_scatter_loop<TB>(ss, lane);
        if (stores<TB>(lane)) { warp_ss[warp][lane >> kOwner<TB>] = v; }
    }
    __syncthreads();
    if (tid < NB) {
        float sum = 0.0F;
        if (tid < TB) {
#pragma unroll
            for (int w = 0; w < kThreads / 32; ++w) { sum += warp_ss[w][tid]; }
        }
        ss_s[tid] = sum;
    }

    float acc[NT][4] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int kl = (kq * 4 + i) * 32;
#if NINFERNO_HAS_PDL
        const MDec& di = dec[i];
#else // no early start to hide it under: decode as the codes arrive, in fewer registers
        const MDec di = mdecode<F>(ha, hb, ca[i], cb[i], k_base + kl);
#endif
        mma_chunk<F, NT>(di, &act[0][0][0], kMPitch, NB * kMPitch, kl, &asum[0][kq * 4 + i],
                         kMChunks, lane, acc);
    }
    if constexpr (Paired) {
        static_assert(!kCluster && TB == 16 && kMRows * TB == 2 * kThreads);
        // Keep a pair of adjacent tokens in one transaction. Swap the eight-token halves
        // every other row pair so the four stores of an MMA fragment use distinct banks.
        const int row = mt * 16 + g;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int pos                                  = (nt * 8 + 2 * q) ^ ((row & 2) ? 8 : 0);
            *reinterpret_cast<float2*>(&red[kq][row][pos]) = make_float2(acc[nt][0], acc[nt][1]);
            *reinterpret_cast<float2*>(&red[kq][row + 8][pos]) =
                make_float2(acc[nt][2], acc[nt][3]);
        }
        __syncthreads();
        const int r   = tid / (TB / 2);
        const int pos = (2 * tid % TB) ^ ((r & 2) ? 8 : 0);
        float2 v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = *reinterpret_cast<const float2*>(&red[j][r][pos]);
        const float a                          = v[0].x + v[1].x + v[2].x + v[3].x;
        const float b                          = v[0].y + v[1].y + v[2].y + v[3].y;
        auto* target                           = p.part + (rg * splits + split) * kMRows * TB;
        reinterpret_cast<float2*>(target)[tid] = make_float2(a, b);
    } else {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int t0                     = nt * 8 + 2 * q;
            red[kq][mt * 16 + g][t0]         = acc[nt][0];
            red[kq][mt * 16 + g][t0 + 1]     = acc[nt][1];
            red[kq][mt * 16 + g + 8][t0]     = acc[nt][2];
            red[kq][mt * 16 + g + 8][t0 + 1] = acc[nt][3];
        }
        __syncthreads();
        for (int idx = tid; idx < kMRows * NB; idx += kThreads) {
            const int rr = idx / NB, t = idx % NB;
            const float dot = red[0][rr][t] + red[1][rr][t] + red[2][rr][t] + red[3][rr][t];
            if constexpr (Short) {
                if (t < TB) p.part[((rg * splits + split) * kMRows + rr) * TB + t] = dot;
            } else {
                part_s[rr][t] = dot;
            }
        }
    }
    const int per_stream = p.hidden / kMSlice;

    if constexpr (kCluster) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        cg::cluster_group cluster = cg::this_cluster();
        const int rank            = static_cast<int>(cluster.block_rank());
        cluster.sync();
        if (tid < S * TB) {
            const int s = tid / TB, t = tid % TB;
            float sum = 0.0F;
            for (int j = 0; j < per_stream; ++j) {
                sum += cluster.map_shared_rank(&ss_s[0], s * per_stream + j)[t];
            }
            const float rs = rsqrtf(sum / static_cast<float>(p.hidden) + p.eps);
            rstd_s[s][t]   = rs;
            if (rg == 0 && rank == 0 && t < p.tokens) { p.rstd[t * S + s] = rs; }
        }
        __syncthreads();
        constexpr int rows_per_rank = kMRows / kMCluster;
        if (tid < rows_per_rank * TB) {
            const int rr = rank * rows_per_rank + tid / TB, t = tid % TB, n = row0 + rr;
            if (n < p.n && t < p.tokens) {
                float y = 0.0F;
                for (int j = 0; j < kMCluster; ++j) {
                    y = fmaf(rstd_s[j / per_stream][t],
                             cluster.map_shared_rank(&part_s[0][0], j)[rr * NB + t], y);
                }
                y *= 1.0F / S;
                if (n < L) {
                    p.lo[t * L + n] = y * sigmoidf_(y);
                } else {
                    p.inject[t * S + (n - L)] = y;
                }
            }
        }
        cluster.sync();
#endif
    } else {
        if constexpr (!Ticket) {
            __syncthreads();
            for (int idx = tid; idx < kMRows * TB; idx += kThreads) {
                const int rr = idx / TB, t = idx % TB;
                p.part[((rg * splits + split) * kMRows + rr) * TB + t] = part_s[rr][t];
            }
        }
        if (tid < TB) { p.ss_part[(rg * splits + split) * TB + tid] = ss_s[tid]; }
        __threadfence();
        __syncthreads();
        if (tid == 0) { last = atomicAdd(&p.tickets[rg], 1) == splits - 1; }
        __syncthreads();
        if (!last) { return; }
        __threadfence();
        if constexpr (Short) {
            // Each warp writes whole rows. Four streams of at most eight
            // inverse norms fit in its lanes. Read the dots in parallel
            // with the squares and share the norms inside the warp.
            static_assert(kMRows == 32 && S * TB <= 32);
            if (tid < kMRows * TB) {
                constexpr int per = kMCluster / S;
                const int t = tid % TB, n = row0 + tid / TB;
                float sums[kMCluster];
#pragma unroll
                for (int j = 0; j < kMCluster; ++j) {
                    sums[j] = __ldcg(p.part + (rg * kMCluster + j) * kMRows * TB + tid);
                }
                const int stream_id = lane / TB;
                float v             = 0.0F;
                if (stream_id < S) {
#pragma unroll
                    for (int j = 0; j < per; ++j) {
                        v += __ldcg(p.ss_part + (rg * kMCluster + stream_id * per + j) * TB + t);
                    }
                    v = rsqrtf(v / static_cast<float>(p.hidden) + p.eps);
                    if (rg == 0 && warp == 0 && t < p.tokens) p.rstd[t * S + stream_id] = v;
                }
                float y = 0.0F;
#pragma unroll
                for (int h = 0; h < S; ++h) {
                    const float rs = __shfl_sync(0xffffffffU, v, h * TB + t);
#pragma unroll
                    for (int j = 0; j < per; ++j) y = fmaf(rs, sums[h * per + j], y);
                }
                if (n < p.n && t < p.tokens) {
                    y *= 1.0F / S;
                    if (n < L)
                        p.lo[t * L + n] = y * sigmoidf_(y);
                    else
                        p.inject[t * S + n - L] = y;
                }
            }
        } else if constexpr (Paired) {
            // The same sixteen slices as a cluster. Issue both reads per thread for every
            // slice before computing the inverse norms. Consume them in the original order.
            constexpr int per = kMCluster / S;
            const int output = 2 * tid, t0 = output % TB, n = row0 + output / TB;
            const auto* origin = p.part + rg * kMCluster * kMRows * TB + output;
            float2 sums[kMCluster];
#pragma unroll
            for (int j = 0; j < kMCluster; ++j) {
                sums[j] = __ldcg(reinterpret_cast<const float2*>(origin + j * kMRows * TB));
            }
            if (tid < S * TB) {
                const int s = tid / TB, t = tid % TB;
                float sum = 0.0F;
#pragma unroll
                for (int j = 0; j < per; ++j) {
                    sum += __ldcg(p.ss_part + (rg * kMCluster + s * per + j) * TB + t);
                }
                const float rs = rsqrtf(sum / static_cast<float>(p.hidden) + p.eps);
                rstd_s[s][t]   = rs;
                if (rg == 0 && t < p.tokens) { p.rstd[t * S + s] = rs; }
            }
            __syncthreads();
            float a = 0.0F, b = 0.0F;
#pragma unroll
            for (int j = 0; j < kMCluster; ++j) {
                a = fmaf(rstd_s[j / per][t0], sums[j].x, a);
                b = fmaf(rstd_s[j / per][t0 + 1], sums[j].y, b);
            }
            const auto finish = [&](int t, float v) {
                if (n >= p.n || t >= p.tokens) { return; }
                const float y = v * (1.0F / S);
                if (n < L) {
                    p.lo[t * L + n] = y * sigmoidf_(y);
                } else {
                    p.inject[t * S + n - L] = y;
                }
            };
            finish(t0, a);
            finish(t0 + 1, b);
        } else {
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
            for (int idx = tid; idx < kMRows * TB; idx += kThreads) {
                const int rr = idx / TB, t = idx % TB, n = row0 + rr;
                if (n >= p.n || t >= p.tokens) { continue; }
                float y = 0.0F;
                for (int j = 0; j < splits; ++j) {
                    y = fmaf(rstd_s[j / per_stream][t],
                             __ldcg(p.part + ((rg * splits + j) * kMRows + rr) * TB + t), y);
                }
                y *= 1.0F / S;
                if (n < L) {
                    p.lo[t * L + n] = y * sigmoidf_(y);
                } else {
                    p.inject[t * S + (n - L)] = y;
                }
            }
        }
        if (tid == 0) { p.tickets[rg] = 0; }
    }
}

// The down projection of a wide call, down_mma_kernel's arithmetic in its order, so its bytes, in
// one of two cuts of kWideColumns columns of a 512-value slice. For throughput a CTA has every row
// of the weight, a warp sixteen, so each activation is staged once, and a warp takes the slice's
// quarters in turn. A call that would leave SMs idle has the rows in bands (grid z), a band a CTA,
// four warps to sixteen rows, a quarter each, at the same time. down_reduce_kernel adds the slices
// up.
constexpr int kWideTiles   = 4;
constexpr int kWideColumns = 8 * kWideTiles;
constexpr int kWideWarps   = 17; // the 256 rows of the low rank and the inject rows
constexpr int kBandTiles   = 4;  // sixteens of rows a band; the last has the one left over too
constexpr int kBandWarps   = 4 * (kBandTiles + 1);

template <Fmt F>
struct WideStage {
    __nv_bfloat16 act[2][kWideColumns][kMPitch];
    float asum[kWideColumns][kMChunks];
    // four lanes' parts of the squares of 64 values and of an asum
    float squares[kWideColumns][8][4];
    float sums[has_min(F) ? kWideColumns : 1][kMChunks][4];
};

// The last two steps of a reduce over 4 j + q, by q.
__device__ __forceinline__ float last_steps(const float (&v)[4]) {
    return (v[0] + v[2]) + (v[1] + v[3]);
}

template <Fmt F>
struct Quarter { // 128 values of the lane's two rows
    MHead<F> ha, hb;
    MChunk<F> ca[4], cb[4];
};

template <Fmt F>
__device__ __forceinline__ Quarter<F> load_quarter(const WRef& w, int ra, int rb, int k, int q) {
    Quarter<F> r;
    r.ha = load_mhead<F>(w, ra, k);
    r.hb = load_mhead<F>(w, rb, k);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        r.ca[i] = load_mchunk<F>(w, ra, k + 32 * i, q);
        r.cb[i] = load_mchunk<F>(w, rb, k + 32 * i, q);
    }
    return r;
}

// R' at the values k, k + 1 of the call's column t.
__device__ __forceinline__ float2 entry_pair(const DownParams& p, int t, int k, int stream) {
    const long long at = static_cast<long long>(t) * S * p.hidden + k;
    if (p.entry == static_cast<int>(Qwen4HcEntry::Plain)) {
        return *reinterpret_cast<const float2*>(p.res_in + at);
    }
    const long long from = p.entry == static_cast<int>(Qwen4HcEntry::Widen)
                               ? at
                               : static_cast<long long>(t) * p.hidden + k - stream * p.hidden;
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p.block + from));
    if (p.entry != static_cast<int>(Qwen4HcEntry::Combine)) { return b; }
    const float w  = 2.0F * sigmoidf_(p.inj_in[t * S + stream]);
    const float2 x = *reinterpret_cast<const float2*>(p.res_in + at);
    return make_float2(fmaf(w, b.x, x.x), fmaf(w, b.y, x.y));
}

template <Fmt F, bool kBands>
__global__ void __launch_bounds__(32 * (kBands ? kBandWarps : kWideWarps), 1)
    down_wide_kernel(DownParams p) {
    constexpr int NT = kWideTiles, NB = kWideColumns;
    extern __shared__ __align__(16) char shared[];
    auto& stage   = *reinterpret_cast<WideStage<F>*>(shared);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;
    const int warps = blockDim.x / 32, K = S * p.hidden, k_base = blockIdx.x * kMSlice;
    const int first = blockIdx.y * NB, stream = k_base / p.hidden;
    const int tile = kBands ? warp >> 2 : warp, quarter = kBands ? warp & 3 : 0;
    const int band = blockIdx.z * kBandTiles, row = (band + tile) * 16;
    const bool computes = tile < kBandTiles || !kBands || blockIdx.z + 1 == gridDim.z;
    const int ra = min(row + g, p.n - 1), rb = min(row + g + 8, p.n - 1);
    Quarter<F> next = load_quarter<F>(p.w, ra, rb, k_base + 128 * quarter, q);
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();

    // A warp stages a column. A lane has every fourth pair of 64 values, so that it adds up alone
    // what reduce_scatter and stage_pair add by shuffles, in their order. (For sm_8x a shuffle in a
    // loop is also a function call, for a warp that may be split, and what lives across one is
    // spilled: that was half of this kernel's DRAM writes.)
    const bool writes = blockIdx.z == 0; // the residual and the norms' parts, once
    for (int column = warp; column < NB; column += warps) {
        const int t       = first + column;
        const bool inside = t < p.tokens;
        float2 r[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            r[j] = inside ? entry_pair(p, t, k_base + 64 * g + 2 * (4 * j + q), stream)
                          : make_float2(0.0F, 0.0F);
        }
        float squares[8], sums[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int pair = 32 * g + 4 * j + q, k = k_base + 2 * pair;
            if (writes && inside && p.res_out != nullptr) {
                *reinterpret_cast<float2*>(p.res_out + static_cast<long long>(t) * K + k) = r[j];
            }
            const float2 gm = *reinterpret_cast<const float2*>(p.gamma + k);
            const float2 a  = make_float2(r[j].x * gm.x, r[j].y * gm.y);
            split_pair(stage.act, column, pair, a);
            squares[j] = fmaf(r[j].x, r[j].x, r[j].y * r[j].y);
            sums[j]    = a.x + a.y;
        }
        stage.squares[column][g][q] = ((squares[0] + squares[4]) + (squares[2] + squares[6])) +
                                      ((squares[1] + squares[5]) + (squares[3] + squares[7]));
        if constexpr (has_min(F)) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                stage.sums[column][2 * g + h][q] =
                    (sums[4 * h] + sums[4 * h + 2]) + (sums[4 * h + 1] + sums[4 * h + 3]);
            }
        }
    }
    __syncthreads();
    if (writes && tid < NB && first + tid < p.tokens) {
        float sum = 0.0F;
#pragma unroll
        for (int w = 0; w < 8; ++w) { sum += last_steps(stage.squares[tid][w]); }
        p.ss_part[(first + tid) * gridDim.x + blockIdx.x] = sum;
    }
    if constexpr (has_min(F)) {
        for (int i = tid; i < NB * kMChunks; i += blockDim.x) {
            stage.asum[i / kMChunks][i % kMChunks] =
                last_steps(stage.sums[i / kMChunks][i % kMChunks]);
        }
        __syncthreads();
    }

    const auto quarter_sums = [&](const Quarter<F>& now, int kq, float (&acc)[NT][4]) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int kl = 128 * kq + 32 * i;
            const MDec d = mdecode<F>(now.ha, now.hb, now.ca[i], now.cb[i], k_base + kl);
            mma_chunk<F, NT>(d, &stage.act[0][0][0], kMPitch, NB * kMPitch, kl,
                             &stage.asum[0][4 * kq + i], kMChunks, lane, acc);
        }
    };
    // Element e of a tile's sums: column 8 (e / 4) + 2 q + (e & 1), row g + 4 (e & 2).
    const auto store = [&](int in_row, int in_lane, int e, float sum) {
        const int t = first + 8 * (e / 4) + 2 * (in_lane & 3) + (e & 1),
                  n = in_row + (in_lane >> 2) + 4 * (e & 2);
        if (t < p.tokens && n < p.n) {
            p.part[(static_cast<long long>(t) * gridDim.x + blockIdx.x) * p.n + n] = sum;
        }
    };
    if constexpr (kBands) {
        float acc[NT][4] = {};
        if (computes) { quarter_sums(next, quarter, acc); }
        __syncthreads();
        // The activations are spent: their place takes the quarters' sums.
        auto& sums = *reinterpret_cast<float (*)[kBandTiles + 1][4 * NT][32]>(shared);
#pragma unroll
        for (int e = 0; e < 4 * NT; ++e) { (&sums)[quarter][tile][e][lane] = acc[e / 4][e % 4]; }
        __syncthreads();
        if (!computes) { return; }
        // A warp adds up a quarter of its tile.
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            const int e = NT * quarter + i;
            float sum   = (&sums)[0][tile][e][lane];
#pragma unroll
            for (int kq = 1; kq < 4; ++kq) { sum += (&sums)[kq][tile][e][lane]; }
            store(row, lane, e, sum);
        }
    } else {
        float part[NT][4];
        for (int kq = 0; kq < 4; ++kq) {
            const Quarter<F> now = next;
            if (kq < 3) { next = load_quarter<F>(p.w, ra, rb, k_base + 128 * (kq + 1), q); }
            float acc[NT][4] = {};
            quarter_sums(now, kq, acc);
#pragma unroll
            for (int e = 0; e < 4 * NT; ++e) {
                part[e / 4][e % 4] =
                    kq == 0 ? acc[e / 4][e % 4] : part[e / 4][e % 4] + acc[e / 4][e % 4];
            }
        }
#pragma unroll
        for (int e = 0; e < 4 * NT; ++e) { store(row, lane, e, part[e / 4][e % 4]); }
    }
}

// The slices of a wide call's down projection added up, a CTA a column: the norms, lo, inject.
__global__ void __launch_bounds__(kThreads) down_reduce_kernel(DownParams p) {
    __shared__ float rs[S];
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int t = blockIdx.x, tid = threadIdx.x;
    const int per_stream = p.hidden / kMSlice, splits = S * per_stream;
    if (tid < S) {
        float sum = 0.0F;
        for (int j = 0; j < per_stream; ++j) {
            sum += p.ss_part[t * splits + tid * per_stream + j];
        }
        rs[tid]             = rsqrtf(sum / static_cast<float>(p.hidden) + p.eps);
        p.rstd[t * S + tid] = rs[tid];
    }
    __syncthreads();
    const auto row = [&](int n) {
        const float* part = p.part + static_cast<long long>(t) * splits * p.n + n;
        float y           = 0.0F;
        for (int j = 0; j < splits; j += 4) { // H is a multiple of 512: four streams' slices
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { v[i] = part[static_cast<long long>(j + i) * p.n]; }
#pragma unroll
            for (int i = 0; i < 4; ++i) { y = fmaf(rs[(j + i) / per_stream], v[i], y); }
        }
        return y * (1.0F / S);
    };
    static_assert(kThreads == L, "a thread a value of the low rank");
    const float y = row(tid), lo = y * sigmoidf_(y);
    p.lo[static_cast<long long>(t) * L + tid] = lo;
    if (L + tid < p.n) { p.inject[t * S + tid] = row(L + tid); }
    // A warp's 32 values added up in stage_pair's order: a pair, then the pairs 8, 4, 2, 1 apart.
    float sum = lo + __shfl_xor_sync(0xffffffffU, lo, 1);
#pragma unroll
    for (int o = 16; o > 1; o >>= 1) { sum += __shfl_xor_sync(0xffffffffU, sum, o); }
    if ((tid & 31) == 0) { p.lo_sums[t * (L / 32) + (tid >> 5)] = sum; }
}

constexpr int kUpWarps     = 4;  // a warp's tile is 4 channels
constexpr int kTileUpWarps = 16; // of a call of one wide tile (up_in_a_tile)
constexpr int kUpPitch     = L + 16;
constexpr int kUpChunks    = L / 32;

// The up projection on tensor cores. A warp: one m16 tile, rows s * H + c for 4 channels c and
// the 4 streams s (tile row i = 4 s + j), all of K = 256. The epilogue: the lane's two streams,
// the other two from lane ^ 16, the gate times the norm, the streams' mean.
// Eight resident CTAs restrict each thread to 64 registers on SM8x and
// spill the Q6_K row's two code planes and per-16 scales.
template <Fmt F, int TB, int Warps = kUpWarps>
__global__ void __launch_bounds__(32 * Warps, (TB > 8 || F == Fmt::Q6K) ? 1 : kUpMinBlocks)
    up_mma_kernel(UpParams call) {
    // The PDL path already has the full register file and decodes before the wait.
    constexpr bool packed = F == Fmt::Q6K && TB <= 8 && !NINFERNO_HAS_PDL;
    const UpParams p      = call.pass<TB>();
    constexpr int NT = TB > 8 ? TB / 8 : 1, NB = 8 * NT;
    __shared__ __align__(16) __nv_bfloat16 los[2][NB][kUpPitch];
    __shared__ float lsum[NB][kUpChunks];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, q = lane & 3;
    const int c  = (blockIdx.x * Warps + warp) * 4 + (g & 3);
    const int sa = g >> 2, sb = sa + 2;
    const int ra = sa * p.hidden + c, rb = sb * p.hidden + c;
    const MHead<F> ha = load_mhead<F>(p.w, ra, 0);
    const MHead<F> hb = load_mhead<F>(p.w, rb, 0);
    MChunk<F> ca[kUpChunks], cb[kUpChunks];
#pragma unroll
    for (int i = 0; i < kUpChunks; ++i) {
        ca[i] = load_mchunk<F>(p.w, ra, i * 32, q);
        cb[i] = load_mchunk<F>(p.w, rb, i * 32, q);
    }
    pdl::trigger_dependents();
#if NINFERNO_HAS_PDL
    MDec dec[kUpChunks];
#    pragma unroll
    for (int i = 0; i < kUpChunks; ++i) {
        dec[i] = mdecode<F, packed>(ha, hb, ca[i], cb[i], i * 32);
    }
#endif
    pdl::wait_for_dependencies();

    // lo, a warp 64 values of a column a piece, and the epilogue's normalized inputs, loads
    // together.
    constexpr int kLoads = 4 * TB / Warps;
    static_assert(kLoads * Warps == 4 * TB, "whole pieces");
    float2 lv[kLoads];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
        const int piece = i * Warps + warp, t = min(piece / 4, p.tokens - 1);
        lv[i] = __ldcg(reinterpret_cast<const float2*>(p.lo + static_cast<long long>(t) * L +
                                                       64 * (piece % 4) + 2 * lane));
    }
    const int K = S * p.hidden;
    float xa[NT][2], xb[NT][2];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int t = min(nt * 8 + 2 * q + j, p.tokens - 1);
            xa[nt][j]   = __ldcg(p.res + static_cast<long long>(t) * K + ra) *
                        __ldcg(p.rstd + t * S + sa) * p.gamma[ra];
            xb[nt][j] = __ldcg(p.res + static_cast<long long>(t) * K + rb) *
                        __ldcg(p.rstd + t * S + sb) * p.gamma[rb];
        }
    }
#pragma unroll
    for (int i = 0; i < 4 * NB / Warps; ++i) {
        const int piece = i * Warps + warp, t = piece / 4;
        const bool on = i < kLoads && t < p.tokens;
        stage_pair<F>(los, lsum, t, 32 * (piece % 4) + lane,
                      on ? lv[i < kLoads ? i : 0] : make_float2(0.0F, 0.0F));
    }
    __syncthreads();

    float acc[NT][4] = {};
#pragma unroll
    for (int i = 0; i < kUpChunks; ++i) {
#if NINFERNO_HAS_PDL
        const MDec& di = dec[i];
#else
        const MDec di = mdecode<F, packed>(ha, hb, ca[i], cb[i], i * 32);
#endif
        mma_chunk<F, NT>(di, &los[0][0][0], kUpPitch, NB * kUpPitch, i * 32, &lsum[0][i], kUpChunks,
                         lane, acc);
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float m = xa[nt][j] * sigmoidf_(acc[nt][j]) + xb[nt][j] * sigmoidf_(acc[nt][2 + j]);
            m += __shfl_xor_sync(0xffffffffU, m, 16);
            const int t = nt * 8 + 2 * q + j;
            if (lane < 16 && t < p.tokens) {
                p.out[static_cast<long long>(t) * p.hidden + c] = __float2bfloat16(m * (1.0F / S));
            }
        }
    }
}

// Four adjacent values of an FP32 activation give the MMA lane two words of high BF16
// and two of the rounded remainder. A single shared load gets both parts in their original
// order. Exchange four-channel normalized residuals within the warp in token-pair order.
__device__ __forceinline__ uint4 q8_activation_packet(float4 a) {
    const auto hi0 = __floats2bfloat162_rn(a.x, a.y);
    const auto hi1 = __floats2bfloat162_rn(a.z, a.w);
    const float2 b = __bfloat1622float2(hi0);
    const float2 c = __bfloat1622float2(hi1);
    return make_uint4(*reinterpret_cast<const unsigned*>(&hi0),
                      *reinterpret_cast<const unsigned*>(&hi1), bf16_pair(a.x - b.x, a.y - b.y),
                      bf16_pair(a.z - c.x, a.w - c.y));
}

template <int NT, int kPacketWarps>
__global__ void __launch_bounds__(32 * kPacketWarps, 1) up_q8_packet_kernel(UpParams p) {
    constexpr int packets = L / 4, pitch = packets + 4;
    constexpr int stride = 12; // Eight tokens, plus four to offset alternate streams by 16 banks.
    static_assert(L == 256 && S == 4);
    __shared__ uint4 sh[8 * NT][pitch];
    __shared__ float4 co[NT][kPacketWarps][S][stride];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;
    const int c0 = (int(blockIdx.x) * kPacketWarps + warp) * 4, c = c0 + (g & 3);
    const int sa = g >> 2, sb = sa + 2, ra = sa * p.hidden + c, rb = sb * p.hidden + c;
    // Exactly eight scales per row. All four lanes of a quad use the same vector.
    const auto scales = [&](int row) {
        return __ldg(reinterpret_cast<const uint4*>(p.w.scales + 16 * row));
    };
    const auto scaleA = scales(ra), scaleB = scales(rb);
    const auto code = [&](int row, int i, int h) {
        return __ldg(reinterpret_cast<const unsigned*>(p.w.codes) + row * (L / 4) + i * 8 + h * 4 +
                     q);
    };
#if NINFERNO_HAS_PDL
    // Immutable weight rows can arrive while Down runs: these matrices are bound in Device memory
    // for the whole run (the expert offload moves the routed experts' banks alone). Keep the codes
    // packed across the wait. All residual and activation reads follow it.
    unsigned data[kUpChunks][2][2];
#    pragma unroll
    for (int i = 0; i < kUpChunks; ++i) {
#    pragma unroll
        for (int h = 0; h < 2; ++h) {
            data[i][h][0] = code(ra, i, h);
            data[i][h][1] = code(rb, i, h);
        }
    }
#endif
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int stream_id = lane >> 3, ix = lane & 7;
    const int row = stream_id * p.hidden + c0;
    float4 residual[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int t  = min(8 * nt + 2 * (ix & 3) + (ix >> 2), p.tokens - 1);
        residual[nt] = __ldcg(reinterpret_cast<const float4*>(p.res + (t * S) * p.hidden + row));
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int t    = min(8 * nt + 2 * (ix & 3) + (ix >> 2), p.tokens - 1);
        const float rs = __ldcg(p.rstd + t * S + stream_id);
        const auto ga  = __ldg(reinterpret_cast<const float4*>(p.gamma + row));
        const auto r   = residual[nt];
        co[nt][warp][stream_id][ix] =
            make_float4(r.x * rs * ga.x, r.y * rs * ga.y, r.z * rs * ga.z, r.w * rs * ga.w);
    }
    // A duplicated final column only fills otherwise unused MMA lanes.
    constexpr int rounds = 8 * NT * packets / (kPacketWarps * 32);
    float4 lo[rounds];
    const int j = (warp & 1) * 32 + lane;
#pragma unroll
    for (int i = 0; i < rounds; ++i) {
        const int t = min((warp >> 1) + i * (kPacketWarps / 2), p.tokens - 1);
        lo[i]       = __ldcg(reinterpret_cast<const float4*>(p.lo) + t * packets + j);
    }
#pragma unroll
    for (int i = 0; i < rounds; ++i) {
        sh[(warp >> 1) + i * (kPacketWarps / 2)][j] = q8_activation_packet(lo[i]);
    }
    __syncthreads();

    float acc[NT][4] = {};
#pragma unroll
    for (int i = 0; i < kUpChunks; ++i) {
        const auto scale = [&](const uint4& v) {
            return half_word(reinterpret_cast<const unsigned*>(&v)[i / 2] >> (16 * (i & 1)));
        };
        const float scA = scale(scaleA), scB = scale(scaleB);
        unsigned frag[2][4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            // Interleave each byte with 0x43. The first mask gives 128 + (x & 127),
            // the second 128 for a nonnegative byte and 256 for a negative one.
            // Their BF16 difference is the exact signed integer, including -128.
            const auto pair = [](unsigned x, int off) {
                const unsigned v = __byte_perm(x, 0x43, off ? 0x4342 : 0x4140);
                const unsigned a = v & 0xff7fff7fU;
                const unsigned b = v & 0xff80ff80U;
                unsigned z;
                asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(z) : "r"(b), "r"(0xbf80bf80U), "r"(a));
                return z;
            };
#if NINFERNO_HAS_PDL
            const auto a = data[i][h][0], b = data[i][h][1];
#else
            const auto a = code(ra, i, h), b = code(rb, i, h);
#endif
            frag[h][0] = pair(a, 0);
            frag[h][1] = pair(b, 0);
            frag[h][2] = pair(a, 1);
            frag[h][3] = pair(b, 1);
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            float dp[4] = {};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const auto x  = sh[8 * nt + g][i * 8 + 4 * h + q];
                const auto* a = frag[h];
                mma_bf16_full_range(dp[0], dp[1], dp[2], dp[3], a[0], a[1], a[2], a[3], x.x, x.y);
                mma_bf16_full_range(dp[0], dp[1], dp[2], dp[3], a[0], a[1], a[2], a[3], x.z, x.w);
            }
#pragma unroll
            for (int t = 0; t < 4; ++t) acc[nt][t] = fmaf(t < 2 ? scA : scB, dp[t], acc[nt][t]);
        }
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const auto* a = reinterpret_cast<const float*>(&co[nt][warp][sa][q + 4 * r]);
            const auto* b = reinterpret_cast<const float*>(&co[nt][warp][sb][q + 4 * r]);
            float m       = a[g & 3] * sigmoidf_(acc[nt][r]) + b[g & 3] * sigmoidf_(acc[nt][2 + r]);
            m += __shfl_xor_sync(0xffffffffU, m, 16);
            const int t = nt * 8 + 2 * q + r;
            if (lane < 16 && t < p.tokens)
                p.out[t * p.hidden + c] = __float2bfloat16(m * (1.0F / S));
        }
    }
}

// The up projection of a wide call. A warp has the m16 tile of up_mma_kernel, four channels by four
// streams, a CTA sixteen warps, and it keeps the weights of its 64 channels decoded in registers
// while it takes units of sixteen columns one after another. What the next unit needs is loaded and
// staged while this one is multiplied. The CTAs, one an SM, share the units of the call evenly, so
// one reads its weights once or twice and not once every 32 columns.
constexpr int kUwWarps = 16, kUwTiles = 2, kUwColumns = 8 * kUwTiles;

template <Fmt F>
struct UpWideSet {
    __nv_bfloat16 los[2][kUwColumns][kUpPitch];
    float x[kUwColumns][S][4 * kUwWarps]; // the residual over its stream's rms
    float sums[has_min(F) ? kUwColumns : 1][kUpChunks];
};

template <Fmt F>
struct UpWideShared {
    UpWideSet<F> set[2];
    float half[kUwWarps][2 * kUwTiles][32]; // two streams' part of the mean, a lane's columns
    // a chunk's scale, with its min or the scale of its second sixteen
    float2 factor[F == Fmt::Bf16 ? 1 : kUwWarps][16][kUpChunks];
};

template <Fmt F>
__global__ void __launch_bounds__(32 * kUwWarps, 1) up_wide_kernel(UpParams p) {
    extern __shared__ __align__(16) char shared[];
    auto& sh      = *reinterpret_cast<UpWideShared<F>*>(shared);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;
    const int sa = g >> 2, sb = sa + 2;
    const unsigned groups = (p.hidden + 4 * kUwWarps - 1) / (4 * kUwWarps);
    const unsigned passes = (p.tokens + kUwColumns - 1) / kUwColumns, units = groups * passes;
    unsigned u         = units * blockIdx.x / gridDim.x;
    const unsigned end = units * (blockIdx.x + 1) / gridDim.x;
    if (u >= end) { return; }
    unsigned group = u / passes, pass = u - group * passes;

    struct Rows { // the lane's part of its two rows' weights, as they are stored
        MHead<F> ha, hb;
        MChunk<F> ca[kUpChunks], cb[kUpChunks];
    };

    unsigned a[2 * kUpChunks][4]; // the A words of the two rows
    float ga, gb;                 // their gamma
    const auto channel = [&]() { return static_cast<int>(group * kUwWarps + warp) * 4 + (g & 3); };
    const auto load_rows = [&]() {
        const int ra = sa * p.hidden + channel(), rb = sb * p.hidden + channel();
        Rows r{};
        if constexpr (F == Fmt::Bf16) {
            // A load a word: two words of one load do not lie as the product wants them, and the
            // compiler then copied four registers before every product.
#pragma unroll
            for (int i = 0; i < 2 * kUpChunks; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    a[i][j] = __ldg(reinterpret_cast<const unsigned*>(
                                        p.w.codes + (j & 1 ? rb : ra) * p.w.row_stride) +
                                    8 * i + 2 * q + (j >> 1));
                }
            }
        } else {
            r.ha = load_mhead<F>(p.w, ra, 0);
            r.hb = load_mhead<F>(p.w, rb, 0);
#pragma unroll
            for (int i = 0; i < kUpChunks; ++i) {
                r.ca[i] = load_mchunk<F>(p.w, ra, i * 32, q);
                r.cb[i] = load_mchunk<F>(p.w, rb, i * 32, q);
            }
        }
        return r;
    };
    const auto decode_rows = [&](const Rows& r) {
        ga = __ldg(p.gamma + sa * p.hidden + channel());
        gb = __ldg(p.gamma + sb * p.hidden + channel());
        if constexpr (F != Fmt::Bf16) {
#pragma unroll
            for (int i = 0; i < kUpChunks; ++i) {
                const MDec d = mdecode<F>(r.ha, r.hb, r.ca[i], r.cb[i], i * 32);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) { a[2 * i + h][j] = d.a[h][j]; }
                }
                if (q == 0) {
                    sh.factor[warp][g][i]     = make_float2(d.sa[0], has_min(F) ? d.ma : d.sa[1]);
                    sh.factor[warp][g + 8][i] = make_float2(d.sb[0], has_min(F) ? d.mb : d.sb[1]);
                }
            }
        }
    };

    // The next unit's columns: a warp loads 128 values of lo a column, and two streams' channels.
    float4 lv[kUwTiles], rv[kUwTiles];
    float nv[kUwTiles], sv = 0.0F;
    const auto column = [&](unsigned ps, int i) {
        return min(static_cast<int>(ps) * kUwColumns + i, p.tokens - 1);
    };
    const auto ask = [&](unsigned gr, unsigned ps) {
        const int tr = column(ps, warp);
#pragma unroll
        for (int i = 0; i < kUwTiles; ++i) {
            const int s = 2 * i + (lane >> 4);
            lv[i]       = __ldcg(reinterpret_cast<const float4*>(
                p.lo + static_cast<long long>(column(ps, 8 * i + (warp >> 1))) * L +
                128 * (warp & 1) + 4 * lane));
            rv[i]       = __ldcg(reinterpret_cast<const float4*>(
                p.res + (static_cast<long long>(tr) * S + s) * p.hidden + gr * 4 * kUwWarps +
                4 * (lane & 15)));
            nv[i]       = __ldcg(p.rstd + tr * S + s);
        }
        if constexpr (has_min(F)) {
            if (tid < kUwColumns * kUpChunks) {
                sv = __ldcg(p.lo_sums + column(ps, tid / kUpChunks) * kUpChunks + tid % kUpChunks);
            }
        }
    };
    const auto stage = [&](UpWideSet<F>& to) {
#pragma unroll
        for (int i = 0; i < kUwTiles; ++i) {
            const float v[4] = {lv[i].x, lv[i].y, lv[i].z, lv[i].w};
            float h[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) { h[j] = __bfloat162float(__float2bfloat16(v[j])); }
            const int col = 8 * i + (warp >> 1), at = 128 * (warp & 1) + 4 * lane;
            *reinterpret_cast<uint2*>(&to.los[0][col][at]) =
                make_uint2(bf16_pair(h[0], h[1]), bf16_pair(h[2], h[3]));
            *reinterpret_cast<uint2*>(&to.los[1][col][at]) = make_uint2(
                bf16_pair(v[0] - h[0], v[1] - h[1]), bf16_pair(v[2] - h[2], v[3] - h[3]));
            *reinterpret_cast<float4*>(&to.x[warp][2 * i + (lane >> 4)][4 * (lane & 15)]) =
                make_float4(rv[i].x * nv[i], rv[i].y * nv[i], rv[i].z * nv[i], rv[i].w * nv[i]);
        }
        if constexpr (has_min(F)) {
            if (tid < kUwColumns * kUpChunks) { to.sums[tid / kUpChunks][tid % kUpChunks] = sv; }
        }
    };

    const Rows rows = load_rows();
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    ask(group, pass);
    decode_rows(rows);
    stage(sh.set[0]);
    __syncthreads();
    const int phase = warp >> 2; // of the four warps on a register file
    bool owes       = false;     // the outputs of the unit before
    int row = 0, first = 0;
    const auto store = [&]() {
#pragma unroll
        for (int e = 0; e < kUwTiles; ++e) {
            const int col = (lane >> 4) * kUwTiles + e,
                      t   = first + (col >> 1) * 8 + 2 * q + (col & 1);
            const float m = sh.half[warp][col][lane] + sh.half[warp][col][lane ^ 16];
            if (t < p.tokens) {
                p.out[static_cast<long long>(t) * p.hidden + row] =
                    __float2bfloat16(m * (1.0F / S));
            }
        }
    };
    for (int i = 0;; ++i) {
        const UpWideSet<F>& now = sh.set[i & 1];
        const bool more         = u + 1 < end;
        const unsigned next     = pass + 1 < passes ? pass + 1 : 0;
        if (more) { ask(next == 0 ? group + 1 : group, next); }
        float acc[kUwTiles][4];
        const auto finish = [&](int nt) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const auto& x  = now.x[nt * 8 + 2 * q + j];
                const float xa = x[sa][4 * warp + (g & 3)] * ga,
                            xb = x[sb][4 * warp + (g & 3)] * gb;
                sh.half[warp][2 * nt + j][lane] =
                    xa * sigmoidf_(acc[nt][j]) + xb * sigmoidf_(acc[nt][2 + j]);
            }
        };
#pragma unroll
        for (int step = 0; step < kUwTiles * kUpChunks; ++step) {
            const int nt = step / kUpChunks, k = step % kUpChunks;
            if (k == 0) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0F; }
            float c[2][4] = {};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned* w = a[2 * k + h];
                float* s          = c[split_scale(F) ? h : 0];
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint2 b = *reinterpret_cast<const uint2*>(
                        &now.los[half][nt * 8 + g][32 * k + 16 * h + 4 * q]);
                    mma_bf16_full_range(s[0], s[1], s[2], s[3], w[0], w[1], w[2], w[3], b.x, b.y);
                }
            }
            if constexpr (F == Fmt::Bf16) {
#pragma unroll
                for (int e = 0; e < 4; ++e) { acc[nt][e] = fmaf(1.0F, c[0][e], acc[nt][e]); }
            } else {
                const float2 f[2] = {sh.factor[warp][g][k], sh.factor[warp][g + 8][k]};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc[nt][e] = fmaf(f[e >> 1].x, c[0][e], acc[nt][e]);
                    if constexpr (split_scale(F)) {
                        acc[nt][e] = fmaf(f[e >> 1].y, c[1][e], acc[nt][e]);
                    }
                    if constexpr (has_min(F)) {
                        acc[nt][e] -= f[e >> 1].y * now.sums[nt * 8 + 2 * q + (e & 1)][k];
                    }
                }
            }
            // The work beside the products, one warp of a register file at a time: the others keep
            // its tensor core busy.
            if (phase == step % 4) {
                if (step / 4 == 0 && owes) { store(); }
                if (step / 4 == 2) { finish(0); }
                if (step / 4 == 3 && more) { stage(sh.set[(i & 1) ^ 1]); }
            }
        }
        finish(1);
        row   = channel();
        first = pass * kUwColumns;
        if (more && next == 0) { // the next channels
            ++group;
            decode_rows(load_rows());
        }
        __syncthreads();
        owes = true;
        if (!more) { break; }
        ++u;
        pass = next;
    }
    store();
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

// R' (written unless Plain), the 1/rms of each stream, BF16 gamma * R' / rms: a CTA a stream a
// column.
// Cache the residual where a lane's complete tile fits in eight registers.
// Keep the original streaming loop for wider inputs.
template <int Rounds, int Entry>
__global__ void __launch_bounds__(kNormThreads) entry_norm_kernel(EntryNormParams p) {
    // A CTA a (stream, column), four consecutive channels a thread a pass.
    __shared__ float part[kNormThreads / 32];
    __shared__ float rstd_s;
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const long long base = static_cast<long long>(t) * S * p.hidden + s * p.hidden;
    if constexpr (Entry >= 0) p.entry = Entry;
    float ss = 0.0F;
    float4 retained[Rounds ? Rounds : 1], weights[Rounds ? Rounds : 1];

    for (int c = 4 * tid, i = 0; Rounds ? i < Rounds : c < p.hidden; c += 4 * kNormThreads, ++i) {
        if constexpr (Rounds > 0) {
            if (c >= p.hidden) continue;
        }
        float r[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) { r[j] = entry_value(p, t, s, c + j); }
        if constexpr (Rounds > 0) {
            weights[i]  = *reinterpret_cast<const float4*>(p.gamma + s * p.hidden + c);
            retained[i] = make_float4(r[0], r[1], r[2], r[3]);
        }
        if (p.res_out != nullptr) {
            *reinterpret_cast<float4*>(p.res_out + base + c) = make_float4(r[0], r[1], r[2], r[3]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) { ss = fmaf(r[j], r[j], ss); }
    }
    ss = warp_sum(ss);
    if (lane == 0) { part[warp] = ss; }
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0F;
        for (int w = 0; w < kNormThreads / 32; ++w) { sum += part[w]; }
        rstd_s = rsqrtf(sum / static_cast<float>(p.hidden) + p.eps);
        if (p.rstd != nullptr) { p.rstd[t * S + s] = rstd_s; }
    }
    __syncthreads();
    const float* res = p.res_out != nullptr ? p.res_out : p.res_in;
    const float rs   = rstd_s;
    for (int c = 4 * tid, i = 0; Rounds ? i < Rounds : c < p.hidden; c += 4 * kNormThreads, ++i) {
        if constexpr (Rounds > 0) {
            if (c >= p.hidden) continue;
        }
        const float4 r = Rounds ? retained[i] : *reinterpret_cast<const float4*>(res + base + c);
        const float4 g =
            Rounds ? weights[i] : *reinterpret_cast<const float4*>(p.gamma + s * p.hidden + c);
        const unsigned w0 = bf16_pair(r.x * rs * g.x, r.y * rs * g.y);
        const unsigned w1 = bf16_pair(r.z * rs * g.z, r.w * rs * g.w);
        *reinterpret_cast<uint2*>(p.xn + base + c) = make_uint2(w0, w1);
    }
}

template <int Rounds>
auto fixed_entry(int entry) {
    switch (static_cast<Qwen4HcEntry>(entry)) {
    case Qwen4HcEntry::Combine:
        return entry_norm_kernel<Rounds, static_cast<int>(Qwen4HcEntry::Combine)>;
    case Qwen4HcEntry::Init:
        return entry_norm_kernel<Rounds, static_cast<int>(Qwen4HcEntry::Init)>;
    case Qwen4HcEntry::Widen:
        return entry_norm_kernel<Rounds, static_cast<int>(Qwen4HcEntry::Widen)>;
    default:
        return entry_norm_kernel<Rounds, static_cast<int>(Qwen4HcEntry::Plain)>;
    }
}

void launch_entry(EntryNormParams p, int tokens, cudaStream_t stream) {
    // Plain has neither a block sigmoid nor a residual store. Its two rounds
    // of values and weights fit across the reduction even on long prompts.
    const bool stream_inputs = p.entry != static_cast<int>(Qwen4HcEntry::Plain) &&
                               (tokens > 16 || tokens * S > device_class().sms);
    const auto kernel = stream_inputs                  ? entry_norm_kernel<0, -1>
                        : p.hidden <= 4 * kNormThreads ? fixed_entry<1>(p.entry)
                        : p.hidden <= 8 * kNormThreads ? fixed_entry<2>(p.entry)
                                                       : entry_norm_kernel<0, -1>;
    CUDA_CHECK(pdl::launch_dependent({dim3(S, tokens), dim3(kNormThreads), 0, stream}, kernel, p));
}

// lo = silu(y / 4) (BF16), inject = y / 4 (FP32) from the down projection's BF16 [N, T]: its
// first `rank` rows are the low rank, the rest (if any) the inject rows.
template <bool Joined>
__global__ void lo_contiguous_kernel(const __nv_bfloat16* y, int n, int rank, int tokens,
                                     __nv_bfloat16* lo, float* inject) {
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const long long i  = blockIdx.x;
    const long long at = Joined ? i * n + threadIdx.x : i * blockDim.x + threadIdx.x;
    if (Joined ? threadIdx.x >= n : at >= static_cast<long long>(rank) * tokens) return;
    const float v = __bfloat162float(y[at]) * (1.0F / S);
    if (Joined && threadIdx.x >= rank) {
        inject[i * S + threadIdx.x - rank] = v;
    } else {
        lo[Joined ? i * rank + threadIdx.x : at] = __float2bfloat16(v * sigmoidf_(v));
    }
}

__global__ void lo_inject_kernel(const __nv_bfloat16* y, int n, int rank, int tokens,
                                 __nv_bfloat16* lo, float* inject) {
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n) * tokens) { return; }
    const int t = static_cast<int>(idx / n), r = static_cast<int>(idx % n);
    const float v = __bfloat162float(y[idx]) * (1.0F / S);
    if (r < rank) {
        lo[static_cast<long long>(t) * rank + r] = __float2bfloat16(v * sigmoidf_(v));
    } else {
        inject[t * S + (r - rank)] = v;
    }
}

// inject[t, r] = 1/4 <w[r], xn[:, t]> for inject rows stored apart from down (FP32 [S, K]): a CTA
// a (row, column). The same dot the merged rows take through linear(down), in FP32.
template <bool Low>
__global__ void __launch_bounds__(kNormThreads)
    inject_rows_kernel(const float* w, const __nv_bfloat16* xn, int K, float* inject,
                       const __nv_bfloat16* y, int rank, __nv_bfloat16* lo) {
    __shared__ float part[kNormThreads / 32];
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int r = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float* row       = w + static_cast<long long>(r) * K;
    const __nv_bfloat16* x = xn + static_cast<long long>(t) * K;
    if constexpr (Low) {
        // A quartet of dot blocks owns one low column. Split at warp
        // boundaries so default rank 320 takes three warps per block.
        const int width = ((rank - 1) / (32 * S) + 1) * 32;
        const int i     = r * width + tid;
        if (tid < width && i < rank) {
            const auto at = static_cast<long long>(t) * rank + i;
            const float v = __bfloat162float(y[at]) * (1.0F / S);
            lo[at]        = __float2bfloat16(v * sigmoidf_(v));
        }
    }
    float acc              = 0.0F;
    for (int k = tid; k < K; k += kNormThreads) { acc = fmaf(row[k], __bfloat162float(x[k]), acc); }
    acc = warp_sum(acc);
    if ((tid & 31) == 0) { part[tid >> 5] = acc; }
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0F;
        for (int i = 0; i < kNormThreads / 32; ++i) { sum += part[i]; }
        inject[t * S + r] = sum * (1.0F / S);
    }
}

// A prompt tile reuses each FP32 weight across four tokens and each BF16 input
// across two rows. Each dot keeps the lane stride, FFMA order, warp tree and
// ascending sum over warps of inject_rows_kernel.
__global__ void __launch_bounds__(kNormThreads)
    inject_tokens_kernel(const float* w, const __nv_bfloat16* xn, int K, float* inject,
                         int tokens) {
    constexpr int Rows = 2, Tokens = 4, Outputs = Rows * Tokens;
    __shared__ float part[Outputs][kNormThreads / 32];
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int tid = threadIdx.x, row = blockIdx.x * Rows, first = blockIdx.y * Tokens;
    const auto* weight = w + static_cast<long long>(row) * K;
    const __nv_bfloat16* x[Tokens];
#pragma unroll
    for (int i = 0; i < Tokens; ++i) {
        // Pad a final partial tile with its first column. Only real columns store.
        const int t = first + i < tokens ? first + i : first;
        x[i]        = xn + static_cast<long long>(t) * K;
    }
    float acc[Outputs] = {};
    for (int k = tid; k < K; k += kNormThreads) {
        float v[Tokens];
#pragma unroll
        for (int i = 0; i < Tokens; ++i) { v[i] = __bfloat162float(x[i][k]); }
#pragma unroll
        for (int j = 0; j < Rows; ++j) {
            const float a = weight[static_cast<long long>(j) * K + k];
#pragma unroll
            for (int i = 0; i < Tokens; ++i) {
                const int y = i * Rows + j;
                acc[y]      = fmaf(a, v[i], acc[y]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < Outputs; ++i) {
        acc[i] = warp_sum(acc[i]);
        if ((tid & 31) == 0) { part[i][tid >> 5] = acc[i]; }
    }
    __syncthreads();
    if (tid < Outputs && first + tid / Rows < tokens) {
        float sum = 0.0F;
#pragma unroll
        for (int i = 0; i < kNormThreads / 32; ++i) { sum += part[tid][i]; }
        inject[(first + tid / Rows) * S + row + tid % Rows] = sum * (1.0F / S);
    }
}

// One CTA per two tokens on average. Keep at least a wave of blocks, and
// amortize the eight accumulators' reductions over at least 16 FMAs each.
bool tile_inject(int K, int tokens, int sms) { return K >= 16 * kNormThreads && tokens >= 2 * sms; }

// One channel per thread doubles the number of blocks on small grids.
__global__ void gate_lane_kernel(const float* res, const float* rstd, const float* gamma,
                                 const __nv_bfloat16* gate, int hidden, __nv_bfloat16* out) {
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int c = (blockIdx.x * blockDim.x + threadIdx.x), t = blockIdx.y;
    if (c >= hidden) { return; }
    const long long base = static_cast<long long>(t) * S * hidden;
    float m              = 0;
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const long long at = base + s * hidden + c;
        m                  = fmaf(res[at] * rstd[t * S + s] * gamma[s * hidden + c],
                                  sigmoidf_(__bfloat162float(gate[at])), m);
    }
    out[static_cast<long long>(t) * hidden + c] = __float2bfloat16_rn(m * (1.0F / S));
}

// mixed[c, t] = 1/4 sum_s R'[sH + c, t] rstd[s, t] gamma[sH + c] sigmoid(gate[sH + c, t]).
__global__ void gate_mix_kernel(const float* res, const float* rstd, const float* gamma,
                                const __nv_bfloat16* gate, int hidden, __nv_bfloat16* out) {
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int c = 2 * (blockIdx.x * blockDim.x + threadIdx.x), t = blockIdx.y;
    if (c >= hidden) { return; }
    const long long base = static_cast<long long>(t) * S * hidden;
    float2 m             = make_float2(0.0F, 0.0F);
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const long long at = base + s * hidden + c;
        const float2 r     = *reinterpret_cast<const float2*>(res + at);
        const float2 g     = *reinterpret_cast<const float2*>(gamma + s * hidden + c);
        const float2 gt = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + at));
        const float rs  = rstd[t * S + s];
        m.x             = fmaf(r.x * rs * g.x, sigmoidf_(gt.x), m.x);
        m.y             = fmaf(r.y * rs * g.y, sigmoidf_(gt.y), m.y);
    }
    *reinterpret_cast<__nv_bfloat162*>(out + static_cast<long long>(t) * hidden + c) =
        __floats2bfloat162_rn(m.x * (1.0F / S), m.y * (1.0F / S));
}

// Work on pairs while the four stream gates are live. Load adjacent
// gates once per warp, and keep the original scalar path for odd rows.
__global__ void combine_carry_pairs(const float* res, const __nv_bfloat162* block,
                                    const float* inject, int half_hidden, int tokens,
                                    __nv_bfloat162* out) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    for (long long t = blockIdx.y; t < tokens; t += gridDim.y) {
        const auto lane = threadIdx.x & 31;
        const float a   = lane < S ? 2.0F * sigmoidf_(inject[t * S + lane]) : 0.0F;
        float gate[S];
#pragma unroll
        for (int s = 0; s < S; ++s) gate[s] = __shfl_sync(0xffffffffu, a, s);
        if (c >= static_cast<unsigned>(half_hidden)) continue;
        const float2 b = __bfloat1622float2(block[t * half_hidden + c]);
#pragma unroll
        for (int s = 0; s < S; ++s) {
            long long at = (t * S + s) * half_hidden + c;
            float2 x     = reinterpret_cast<const float2*>(res)[at];
            out[at]      = __floats2bfloat162_rn(fmaf(gate[s], b.x, x.x), fmaf(gate[s], b.y, x.y));
        }
    }
}

// A short row of the incoming PLE residual. All four streams
// own their columns even if the output aliases the residual.
__global__ void combine_slice_kernel(const float* res, const __nv_bfloat16* block,
                                     const float* inject, int hidden, float* out) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    const auto row   = blockIdx.y;
    const auto at    = static_cast<long long>(row) * hidden + c;
    const float b    = __bfloat162float(block[static_cast<long long>(row / S) * hidden + c]);
    out[at]          = fmaf(2.0F * sigmoidf_(inject[row]), b, res[at]);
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

// Reuse a block value across all four streams. A lane owns its column in every stream,
// so an in-place residual update never reads another lane's write.
template <class Output>
__global__ void combine_streams_kernel(const float* res, const __nv_bfloat16* block,
                                       const float* inject, int hidden, int tokens, Output* out) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= static_cast<unsigned>(hidden)) return;
    for (long long t = blockIdx.y; t < tokens; t += gridDim.y) {
        const float b = __bfloat162float(block[t * hidden + c]);
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const auto i = t * S + s, at = i * hidden + c;
            const float sum = fmaf(2.0F * sigmoidf_(inject[i]), b, res[at]);
            if constexpr (std::is_same_v<Output, float>)
                out[at] = sum;
            else
                out[at] = __float2bfloat16_rn(sum);
        }
    }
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

template <Fmt F, bool C>
DownFn down_mma_fn(int tb) {
    switch (tb) {
    case 1:
        return down_mma_kernel<F, 1, C>;
    case 2:
        return down_mma_kernel<F, 2, C>;
    case 4:
        return down_mma_kernel<F, 4, C>;
    case 8:
        return down_mma_kernel<F, 8, C>;
    default:
        return down_mma_kernel<F, 16, C>;
    }
}

template <Fmt F>
UpFn up_mma_fn(int tb) {
    switch (tb) {
    case 1:
        return up_mma_kernel<F, 1>;
    case 2:
        return up_mma_kernel<F, 2>;
    case 4:
        return up_mma_kernel<F, 4>;
    case 8:
        return up_mma_kernel<F, 8>;
    case 16:
        return up_mma_kernel<F, 16>;
    default:
        return up_mma_kernel<F, kWideColumns, kTileUpWarps>;
    }
}

template <bool C, bool>
DownFn down_mma_for(Fmt f, int tb) {
    switch (f) {
    case Fmt::Q8:
        return down_mma_fn<Fmt::Q8, C>(tb);
    case Fmt::Bf16:
        return down_mma_fn<Fmt::Bf16, C>(tb);
    case Fmt::Q4K:
        return down_mma_fn<Fmt::Q4K, C>(tb);
    case Fmt::Q5K:
        return down_mma_fn<Fmt::Q5K, C>(tb);
    default:
        return down_mma_fn<Fmt::Q6K, C>(tb);
    }
}

template <bool>
UpFn up_mma_for(Fmt f, int tb) {
    switch (f) {
    case Fmt::Q8:
        return up_mma_fn<Fmt::Q8>(tb);
    case Fmt::Bf16:
        return up_mma_fn<Fmt::Bf16>(tb);
    case Fmt::Q4K:
        return up_mma_fn<Fmt::Q4K>(tb);
    case Fmt::Q5K:
        return up_mma_fn<Fmt::Q5K>(tb);
    default:
        return up_mma_fn<Fmt::Q6K>(tb);
    }
}

// Whether `rgs` clusters of a row group's 16 slices are resident at once on this device (a device
// fact: the cluster form is taken only where every row group runs in one wave).
bool clusters_fit(DownFn fn, int rgs) {
    static std::mutex mutex;
    static std::map<std::pair<int, DownFn>, bool> known;
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    const std::lock_guard<std::mutex> lock(mutex);
    const auto key = std::make_pair(device * 64 + rgs, fn);
    if (const auto it = known.find(key); it != known.end()) { return it->second; }
    bool fits =
        cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess;
    if (fits) {
        cudaLaunchConfig_t config{};
        config.gridDim  = dim3(rgs, kMCluster);
        config.blockDim = dim3(kThreads);
        cudaLaunchAttribute attribute{};
        attribute.id               = cudaLaunchAttributeClusterDimension;
        attribute.val.clusterDim.x = 1;
        attribute.val.clusterDim.y = kMCluster;
        attribute.val.clusterDim.z = 1;
        config.attrs               = &attribute;
        config.numAttrs            = 1;
        int clusters               = 0;
        fits = cudaOccupancyMaxActiveClusters(&clusters, fn, &config) == cudaSuccess &&
               clusters >= rgs;
    }
    (void)cudaGetLastError();
    known.emplace(key, fits);
    return fits;
}

// A launch with the programmatic-dependent attribute where the device has it, and a cluster of
// `cluster_y` CTAs along y when not 0.
template <class P>
void launch_decode(void (*fn)(P), dim3 grid, dim3 block, int cluster_y, cudaStream_t stream,
                   const P& params) {
    cudaLaunchAttribute attributes[2]{};
    unsigned count = 0;
    if (pdl::supported()) {
        attributes[count].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attributes[count].val.programmaticStreamSerializationAllowed = 1;
        ++count;
    }
    if (cluster_y > 0) {
        attributes[count].id               = cudaLaunchAttributeClusterDimension;
        attributes[count].val.clusterDim.x = 1;
        attributes[count].val.clusterDim.y = static_cast<unsigned>(cluster_y);
        attributes[count].val.clusterDim.z = 1;
        ++count;
    }
    cudaLaunchConfig_t config{};
    config.gridDim  = grid;
    config.blockDim = block;
    config.stream   = stream;
    config.attrs    = count > 0 ? attributes : nullptr;
    config.numAttrs = count;
    CUDA_CHECK(cudaLaunchKernelEx(&config, fn, params));
}

template <bool>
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

// Bands of a wide call's rows where their CTAs are little more than the SMs. Measured (us a mix at
// 32 / 64 / 96 / 128 columns, every row a CTA against bands): RTX 5090 39.6 / 43.2 / 46.1 / 47.5
// against 23.2 / 28.8 / 41.1 / 47.5, RTX 4090 46.5 / 52.8 / 54.0 / 56.2 against 26.5 / 34.1 / 55.9
// / 62.2, RTX 4060 Ti 51 / 67 / 110 / 125 against 51 / 88 / 125 / 162.
int wide_bands(int n, int splits, int passes) {
    const int bands = std::max((n + 15) / 16 / kBandTiles, 1);
    return 4 * bands * splits * passes <= 5 * device_class().sms ? bands : 1;
}

template <Fmt F, bool kBands>
void launch_down_wide(const DownParams& p, dim3 grid, cudaStream_t stream) {
    const int tiles = (p.n + 15) / 16, bands = static_cast<int>(grid.z);
    const int warps = kBands ? 4 * (tiles - (bands - 1) * kBandTiles) : tiles;
    need(warps <= (kBands ? kBandWarps : kWideWarps), "qwen4_hc_mix",
         "the down projection has more rows than a CTA");
    static PerDevice<bool> raised;
    allow_dynamic_smem(raised, down_wide_kernel<F, kBands>, sizeof(WideStage<F>));
    CUDA_CHECK(pdl::launch_dependent({grid, dim3(32 * warps), sizeof(WideStage<F>), stream},
                                     down_wide_kernel<F, kBands>, p));
}

template <Fmt F>
void launch_down_wide(const DownParams& p, dim3 grid, cudaStream_t stream) {
    return grid.z > 1 ? launch_down_wide<F, true>(p, grid, stream)
                      : launch_down_wide<F, false>(p, grid, stream);
}

template <bool>
void launch_down_wide(Fmt f, const DownParams& p, dim3 grid, cudaStream_t stream) {
    switch (f) {
    case Fmt::Q8:
        return launch_down_wide<Fmt::Q8>(p, grid, stream);
    case Fmt::Bf16:
        return launch_down_wide<Fmt::Bf16>(p, grid, stream);
    case Fmt::Q4K:
        return launch_down_wide<Fmt::Q4K>(p, grid, stream);
    case Fmt::Q5K:
        return launch_down_wide<Fmt::Q5K>(p, grid, stream);
    case Fmt::Q6K:
        return launch_down_wide<Fmt::Q6K>(p, grid, stream);
    }
}

template <bool>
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

// The CTAs of up_wide_kernel, which share the call's units, `passes` of each of `groups`. An even
// share over the SMs leaves the busiest the fewest units, but gives it units of two groups, whose
// weights it loads one after another. Where whole groups go to a CTA, or whole parts of one, it
// loads once. A load counts as half a unit.
int up_wide_ctas(int groups, int passes, int sms) {
    const auto ceil_div = [](int a, int b) { return (a + b - 1) / b; };
    const int even = std::min(groups * passes, sms), parts = std::min(passes, sms / groups);
    if (parts == 0) { return even; }
    return ceil_div(passes, parts) <= ceil_div(groups * passes, even) ? groups * parts : even;
}

// Whether a wide call goes to up_mma_kernel: one tile, with an SM for each group of channels but
// not two. A CTA of that kernel multiplies while its weights arrive. up_wide_kernel's waits for all
// of them and has two units to multiply then. On an RTX 4060 Ti (34 SMs) a mix of 24 columns takes
// 50 us, 53 with up_wide_kernel.
bool up_in_a_tile(int hidden, int tokens) {
    const int groups = hidden / (4 * kTileUpWarps), sms = device_class().sms;
    return tokens <= kWideColumns && sms >= groups && sms < 2 * groups;
}

template <Fmt F>
void launch_up_wide(const UpParams& p, cudaStream_t stream) {
    constexpr int kChannels = 4 * kUwWarps;
    static PerDevice<bool> raised;
    allow_dynamic_smem(raised, up_wide_kernel<F>, sizeof(UpWideShared<F>));
    const int groups = (p.hidden + kChannels - 1) / kChannels,
              passes = (p.tokens + kUwColumns - 1) / kUwColumns;
    const auto ctas  = static_cast<unsigned>(up_wide_ctas(groups, passes, device_class().sms));
    CUDA_CHECK(pdl::launch_dependent(
        {dim3(ctas), dim3(32 * kUwWarps), sizeof(UpWideShared<F>), stream}, up_wide_kernel<F>, p));
}

template <bool>
void launch_up_wide(Fmt f, const UpParams& p, cudaStream_t stream) {
    switch (f) {
    case Fmt::Q8:
        return launch_up_wide<Fmt::Q8>(p, stream);
    case Fmt::Bf16:
        return launch_up_wide<Fmt::Bf16>(p, stream);
    case Fmt::Q4K:
        return launch_up_wide<Fmt::Q4K>(p, stream);
    case Fmt::Q5K:
        return launch_up_wide<Fmt::Q5K>(p, stream);
    default:
        return launch_up_wide<Fmt::Q6K>(p, stream);
    }
}

struct DecodeSizes {
    std::size_t part, ss, lo, rstd, tickets;
};

DecodeSizes decode_sizes(int hidden, int n, int tokens) {
    const int splits = S * hidden / kDownSlice, bucket = token_bucket(tokens);
    const std::size_t passes = (tokens + bucket - 1) / bucket, tb = passes * bucket;
    // the partials of either geometry: 20-row groups (FMA form) or 32-row groups (MMA form)
    const int rows =
        std::max((n + kDownRows - 1) / kDownRows * kDownRows, (n + kMRows - 1) / kMRows * kMRows);
    return {round256(sizeof(float) * rows * splits * tb),
            round256(sizeof(float) * ((n + kDownRows - 1) / kDownRows) * splits * tb),
            round256(sizeof(float) * L * tokens), round256(sizeof(float) * S * tokens),
            round256(sizeof(int) * kMaxRowGroups * passes)};
}

DecodeSizes wide_sizes(int hidden, int n, int tokens) {
    const std::size_t columns = tokens, splits = S * hidden / kMSlice;
    return {round256(sizeof(float) * n * splits * columns),
            round256(sizeof(float) * splits * columns),
            round256(sizeof(float) * (L + L / 32) * columns), // the values, then their sums
            round256(sizeof(float) * S * columns), 0};
}

struct PrefillSizes {
    std::size_t xn, y, lo, gate, rstd;
};

PrefillSizes prefill_sizes(int hidden, int n, int rank, int tokens) {
    const std::size_t K = static_cast<std::size_t>(S) * hidden;
    return {round256(2 * K * tokens), round256(2 * static_cast<std::size_t>(n) * tokens),
            round256(2 * static_cast<std::size_t>(rank) * tokens), round256(2 * K * tokens),
            round256(sizeof(float) * S * tokens)};
}

constexpr std::size_t kSlack = 4096; // the arena's alignment of each carve

void check_mix(const Qwen4HcEntryInputs& entry, const Qwen4HcMixWeights& w,
               const Qwen4HcMixOutputs& out, int& hidden, int& tokens, int& rank,
               int& inject_rows) {
    const char* op = "qwen4_hc_mix";
    need(is_bf16(out.mixed) && out.mixed.ne[2] == 1 && out.mixed.ne[3] == 1, op,
         "mixed must be a contiguous BF16 [H, T] tensor");
    hidden = out.mixed.ne[0];
    tokens = out.mixed.ne[1];
    need(hidden > 0 && hidden % kDownSlice == 0, op, "H must be a positive multiple of 512");
    need(tokens > 0, op, "T must be positive");
    const int K = S * hidden;
    need(is_f32(w.gamma) && w.gamma.numel() == K, op, "gamma must be contiguous FP32 [4H]");
    rank = w.up.k;
    need(w.up.n == K && rank > 0, op, "up must be [4H, R]");
    need(w.down.qdata != nullptr && w.up.qdata != nullptr, op, "weights must be bound");
    if (w.inject.data != nullptr) {
        need(is_f32(w.inject) && w.inject.numel() == static_cast<long long>(S) * K, op,
             "inject must be FP32 [4, 4H]");
        need(w.down.k == K && w.down.n == rank, op, "down must be [R, 4H] beside its inject rows");
        inject_rows = S;
    } else {
        need(w.down.k == K && (w.down.n == rank || w.down.n == rank + S), op,
             "down must be [R or R + 4, 4H]");
        inject_rows = w.down.n - rank;
    }
    const auto col = [&](const Tensor& t, DType dt, int rows) {
        return t.data != nullptr && t.dtype == dt && t.is_contiguous() && t.ne[0] == rows &&
               t.ne[1] == tokens && t.ne[2] == 1 && t.ne[3] == 1;
    };
    const bool combine = entry.kind == Qwen4HcEntry::Combine;
    need(col(out.residual, DType::FP32, K) || (combine && col(out.residual, DType::FP16, K)), op,
         "out.residual must be FP32 [4H, T], of a Combine FP32 or FP16");
    if (inject_rows > 0) {
        need(col(out.inject, DType::FP32, S), op, "out.inject must be FP32 [4, T]");
    }
    switch (entry.kind) {
    case Qwen4HcEntry::Combine:
        need(col(entry.residual, DType::FP32, K) ||
                 (col(entry.residual, DType::FP16, K) && out.residual.dtype == DType::FP16),
             op, "entry.residual must be FP32 [4H, T], or FP16 as out.residual");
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

// The fused form's launches. A build has one kind of its kernels: tensor cores from sm_80 on, whose
// MMA takes BF16, FMA below. The functions that name them take the constant as an unnamed template
// argument, so the other kind is never instantiated (ptxas spent 7 to 30 minutes on the MMA kernels
// for sm_75, which has to emulate their BF16 and never runs them).
constexpr bool kFusedMma = NINFERNO_BUILD_ARCH >= 80;

template <bool Mma>
void fused_mix(DownParams d, Fmt fd, UpParams u, Fmt fu, WorkspaceArena& workspace,
               cudaStream_t stream) {
    const int hidden = d.hidden, tokens = d.tokens, n = d.n;
    const bool wide     = Mma && tokens > kQwen4HcFusedMaxTokens; // tiles of its own
    const DecodeSizes z = wide ? wide_sizes(hidden, n, tokens) : decode_sizes(hidden, n, tokens);
    const int tb        = wide ? kWideColumns : token_bucket(tokens);
    const int splits    = S * hidden / kDownSlice;
    const int passes    = (tokens + tb - 1) / tb;
    const int bands     = wide ? wide_bands(n, splits, passes) : 1;
    d.part              = static_cast<float*>(workspace.alloc_bytes(z.part).data);
    d.ss_part           = static_cast<float*>(workspace.alloc_bytes(z.ss).data);
    d.lo                = static_cast<float*>(workspace.alloc_bytes(z.lo).data);
    d.rstd              = static_cast<float*>(workspace.alloc_bytes(z.rstd).data);
    d.lo_sums           = wide ? d.lo + static_cast<std::size_t>(L) * tokens : nullptr;
    u.lo                = d.lo;
    u.lo_sums           = d.lo_sums;
    u.rstd              = d.rstd;
    if (!wide) {
        if (int* page = workspace.ticket_page(); page != nullptr && passes == 1) {
            d.tickets = page + arena_tickets::kQwen4Hc;
        } else {
            d.tickets = static_cast<int*>(workspace.alloc_bytes(z.tickets).data);
            CUDA_CHECK(cudaMemsetAsync(d.tickets, 0, z.tickets, stream));
        }
    }
    if constexpr (Mma) {
        if (wide) {
            launch_down_wide<Mma>(fd, d, dim3(splits, passes, bands), stream);
            CUDA_CHECK(pdl::launch_dependent({dim3(tokens), dim3(kThreads), 0, stream},
                                             down_reduce_kernel, d));
            if (up_in_a_tile(hidden, tokens)) {
                launch_decode(up_mma_for<Mma>(fu, kWideColumns), dim3(hidden / (4 * kTileUpWarps)),
                              dim3(32 * kTileUpWarps), 0, stream, u);
            } else {
                launch_up_wide<Mma>(fu, u, stream);
            }
        } else {
            const int mrgs = (n + kMRows - 1) / kMRows;
            DownFn fn      = down_mma_for<true, Mma>(fd, tb);
            const bool cl =
                device_class().features.clusters && splits == kMCluster && clusters_fit(fn, mrgs);
            if (!cl) { fn = down_mma_for<false, Mma>(fd, tb); }
            // The short Q8 ticket uses sixteen slices and three CTAs per SM.
            if constexpr (NINFERNO_BUILD_ARCH >= 80 && NINFERNO_BUILD_ARCH < 90) {
                if (!cl && !pdl::supported() && fd == Fmt::Q8 && splits == kMCluster) {
                    switch (tb) {
                    case 1:
                        fn = down_mma_kernel<Fmt::Q8, 1, false, Mma>;
                        break;
                    case 2:
                        fn = down_mma_kernel<Fmt::Q8, 2, false, Mma>;
                        break;
                    case 4:
                        fn = down_mma_kernel<Fmt::Q8, 4, false, Mma>;
                        break;
                    case 8:
                        fn = down_mma_kernel<Fmt::Q8, 8, false, Mma>;
                        break;
                    }
                }
            }
            // On a serial ticket launch the full tile has exactly two outputs per thread.
            if (!cl && !pdl::supported() && tb == 16 && splits == kMCluster &&
                reinterpret_cast<std::uintptr_t>(d.part) % alignof(float2) == 0) {
                if (fd == Fmt::Bf16) { fn = down_mma_kernel<Fmt::Bf16, 16, false, Mma>; }
                if (fd == Fmt::Q8) { fn = down_mma_kernel<Fmt::Q8, 16, false, Mma>; }
            }
            launch_decode(fn, dim3(mrgs, splits), dim3(kThreads), cl ? kMCluster : 0, stream, d);
            // On the serial path each warp owns four adjacent channels. The 16-byte scale
            // and activation reads require contiguous groups and aligned input planes.
            // Through four columns up_mma_kernel has a tile of four and stages half as much.
            const auto aligned = [](const void* q) {
                return reinterpret_cast<std::uintptr_t>(q) % 16 == 0;
            };
            const int sms         = device_class().sms;
            const bool multi_wave = hidden / 32 > sms;
            // A second packet stages eight columns even if only one is live. When the
            // eight-warp grid already exceeds one CTA per SM, keep the old kernel
            // until at least half the second packet is useful.
            const bool filled = tokens <= 8 || tokens >= 12;
            // With dependent launch use one packet and a grid that fits
            // alongside Down. The larger block saves repeated input staging.
            const bool early      = pdl::supported();
            const bool use_packet = early ? !multi_wave && tokens <= 8 : !multi_wave || filled;
            if (fu == Fmt::Q8 && use_packet && tokens > 4 && tokens <= 16 && hidden > 1024 &&
                hidden % 32 == 0 && u.w.row_stride == L && u.w.blocks == kUpChunks &&
                aligned(u.w.scales) && aligned(u.res) && aligned(u.lo) && aligned(u.gamma)) {
                // Without early launch prefer the smaller block unless doubling fits the grid.
                const bool four_warps = !early && (hidden / 16 <= sms || multi_wave);
                const int warps       = four_warps ? 4 : 8;
                const UpFn packet =
                    four_warps
                        ? (tokens <= 8 ? up_q8_packet_kernel<1, 4> : up_q8_packet_kernel<2, 4>)
                        : (tokens <= 8 ? up_q8_packet_kernel<1, 8> : up_q8_packet_kernel<2, 8>);
                launch_decode(packet, dim3(hidden / (4 * warps)), dim3(32 * warps), 0, stream, u);
                return;
            }
            launch_decode(up_mma_for<Mma>(fu, tb),
                          dim3((hidden + 4 * kUpWarps - 1) / (4 * kUpWarps)), dim3(32 * kUpWarps),
                          0, stream, u);
        }
    } else {
        launch_decode(down_kernel_for<Mma>(fd, tb),
                      dim3((n + kDownRows - 1) / kDownRows, splits, passes), dim3(kThreads), 0,
                      stream, d);
        launch_decode(up_kernel_for<Mma>(fu, tb),
                      dim3((hidden + kUpChannels - 1) / kUpChannels, 1, passes), dim3(kThreads), 0,
                      stream, u);
    }
}

} // namespace

std::size_t qwen4_hc_mix_workspace_bytes(std::int32_t hidden, const Qwen4HcMixWeights& weights,
                                         LinearPolicy policy, std::int32_t max_tokens) {
    need(hidden > 0 && hidden % kDownSlice == 0 && max_tokens > 0, "qwen4_hc_mix_workspace_bytes",
         "H must be a positive multiple of 512 and max_tokens positive");
    // The form changes at most once over the widths, and its carves grow with them.
    std::size_t bytes = 0;
    for (const std::int32_t tokens : {1, max_tokens}) {
        bytes = std::max(bytes, detail::qwen4_hc_form_workspace_bytes(
                                    detail::qwen4_hc_form(weights, policy, tokens), hidden, weights,
                                    policy, max_tokens));
    }
    return bytes;
}

namespace detail {

std::size_t qwen4_hc_form_workspace_bytes(Qwen4HcForm form, std::int32_t hidden,
                                          const Qwen4HcMixWeights& weights, LinearPolicy policy,
                                          std::int32_t max_tokens) {
    const Weight &down = weights.down, &up = weights.up;
    const int n       = down.n;
    std::size_t bytes = 0;
    if (form == Qwen4HcForm::Int8) {
        bytes = int8_mix_workspace_bytes(hidden, n, max_tokens);
    } else if (form == Qwen4HcForm::Fused) {
        for (const DecodeSizes& z :
             {decode_sizes(hidden, n, max_tokens), wide_sizes(hidden, n, max_tokens)}) {
            bytes = std::max(bytes, z.part + z.ss + z.lo + z.rstd + z.tickets);
        }
    } else {
        const PrefillSizes p = prefill_sizes(hidden, n, up.k, max_tokens);
        bytes =
            p.xn + p.y + p.lo + p.gate + p.rstd +
            std::max(
                linear_workspace_capacity_bytes(down.qtype, down.n, down.k, policy, 1, max_tokens),
                linear_workspace_capacity_bytes(up.qtype, up.n, up.k, policy, 1, max_tokens));
    }
    return bytes + kSlack;
}

void qwen4_hc_mix_form(Qwen4HcForm form, const Qwen4HcEntryInputs& entry,
                       const Qwen4HcMixWeights& weights, float eps, LinearPolicy policy,
                       Qwen4HcMixOutputs& out, WorkspaceArena& workspace, cudaStream_t stream) {
    int hidden = 0, tokens = 0, rank = 0, inject_rows = 0;
    check_mix(entry, weights, out, hidden, tokens, rank, inject_rows);
    const Fmt fd       = weight_fmt(weights.down, "qwen4_hc_mix", "down");
    const Fmt fu       = weight_fmt(weights.up, "qwen4_hc_mix", "up");
    const int K        = S * hidden;
    const bool plain   = entry.kind == Qwen4HcEntry::Plain;
    const bool half    = out.residual.dtype == DType::FP16;
    auto* res_out      = plain ? nullptr : static_cast<float*>(out.residual.data);
    const auto* res_in = static_cast<const float*>(entry.residual.data);
    const auto* block  = static_cast<const __nv_bfloat16*>(entry.block_out.data);
    const auto* inj_in = static_cast<const float*>(entry.inject.data);
    const auto* gamma  = static_cast<const float*>(weights.gamma.data);
    auto scope         = workspace.scope();

    need(qwen4_hc_takes(form, weights), "qwen4_hc_mix", "the form does not take these weights");
    need(!half || form == Qwen4HcForm::Int8, "qwen4_hc_mix", "FP16 residuals are the int8 form's");
    if (form == Qwen4HcForm::Int8) {
        Int8Mix m;
        m.down         = weight_ref(weights.down, fd);
        m.up           = weight_ref(weights.up, fu);
        m.down_format  = fd;
        m.up_format    = fu;
        m.rows         = weights.down.n;
        m.hidden       = hidden;
        m.tokens       = tokens;
        m.eps          = eps;
        m.entry        = entry.kind;
        m.kept         = !half                                 ? Kept::Full
                         : entry.residual.dtype == DType::FP16 ? Kept::Half
                                                               : Kept::Narrowed;
        m.residual     = res_in;
        m.block        = block;
        m.inject       = inj_in;
        m.gamma        = gamma;
        m.residual_out = res_out;
        m.inject_out   = inject_rows > 0 ? static_cast<float*>(out.inject.data) : nullptr;
        m.mixed        = static_cast<__nv_bfloat16*>(out.mixed.data);
        int8_mix(m, workspace, stream);
        return;
    }
    if (form == Qwen4HcForm::Fused) {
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
        d.inject  = inject_rows > 0 ? static_cast<float*>(out.inject.data) : nullptr;
        UpParams u;
        u.w      = weight_ref(weights.up, fu);
        u.hidden = hidden;
        u.tokens = tokens;
        u.res    = static_cast<const float*>(out.residual.data);
        u.gamma  = gamma;
        u.out    = static_cast<__nv_bfloat16*>(out.mixed.data);
        fused_mix<kFusedMma>(d, fd, u, fu, workspace, stream);
        return;
    }

    const PrefillSizes z = prefill_sizes(hidden, weights.down.n, rank, tokens);
    Tensor xn            = workspace.alloc(DType::BF16, {K, tokens});
    Tensor y             = workspace.alloc(DType::BF16, {weights.down.n, tokens});
    Tensor lo            = workspace.alloc(DType::BF16, {rank, tokens});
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
    launch_entry(e, tokens, stream);
    linear(xn, weights.down, y, policy, workspace, stream);
    const long long ny = static_cast<long long>(weights.down.n) * tokens;
    // Once the rank fills eight warps, keep the low vector and the four
    // inject values in a single block even for a long prompt.
    const bool joined = weights.down.n != rank && weights.down.n <= 512 &&
                        (rank >= 256 || tokens <= 2 * device_class().sms);
    const auto lo_kernel  = weights.down.n == rank ? lo_contiguous_kernel<false>
                            : joined               ? lo_contiguous_kernel<true>
                                                   : lo_inject_kernel;
    const auto lo_blocks  = joined ? unsigned(tokens) : unsigned((ny + 255) / 256);
    const auto lo_threads = joined ? (weights.down.n + 31) / 32 * 32 : 256;
    // Short separate-inject calls. Each inject row also handles
    // one stripe of the Lo activation before publishing its dot.
    if (weights.inject.data && rank <= 512 && K >= 8192 && tokens <= 16 &&
        tokens <= device_class().sms / S) {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(S, tokens), dim3(kNormThreads), 0, stream}, inject_rows_kernel<true>,
            static_cast<const float*>(weights.inject.data),
            static_cast<const __nv_bfloat16*>(xn.data), K, static_cast<float*>(out.inject.data),
            static_cast<const __nv_bfloat16*>(y.data), rank, static_cast<__nv_bfloat16*>(lo.data)));
    } else {
        CUDA_CHECK(pdl::launch_dependent({dim3(lo_blocks), dim3(lo_threads), 0, stream}, lo_kernel,
                                         static_cast<const __nv_bfloat16*>(y.data), weights.down.n,
                                         rank, tokens, static_cast<__nv_bfloat16*>(lo.data),
                                         inject_rows > 0 ? static_cast<float*>(out.inject.data)
                                                         : nullptr));
        if (weights.inject.data != nullptr) {
            auto* w      = static_cast<const float*>(weights.inject.data);
            auto* x      = static_cast<const __nv_bfloat16*>(xn.data);
            auto* inject = static_cast<float*>(out.inject.data);
            if (tile_inject(K, tokens, device_class().sms)) {
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(S / 2, 1 + (tokens - 1) / 4), dim3(kNormThreads), 0, stream},
                    inject_tokens_kernel, w, x, K, inject, tokens));
            } else {
                CUDA_CHECK(pdl::launch_dependent({dim3(S, tokens), dim3(kNormThreads), 0, stream},
                                                 inject_rows_kernel<false>, w, x, K, inject,
                                                 static_cast<const __nv_bfloat16*>(nullptr), 0,
                                                 static_cast<__nv_bfloat16*>(nullptr)));
            }
        }
    }
    linear(lo, weights.up, gate, policy, workspace, stream);
    const bool scalar  = static_cast<std::int64_t>(hidden) * tokens <= 256 * device_class().wave();
    const int columns  = scalar ? 128 : 256;
    const auto gate_fn = scalar ? gate_lane_kernel : gate_mix_kernel;
    CUDA_CHECK(pdl::launch_dependent({dim3(hidden / columns, tokens), dim3(128), 0, stream},
                                     gate_fn, static_cast<const float*>(out.residual.data),
                                     static_cast<const float*>(rstd), gamma,
                                     static_cast<const __nv_bfloat16*>(gate.data), hidden,
                                     static_cast<__nv_bfloat16*>(out.mixed.data)));
}

} // namespace detail

// The form of a call. Measured (ninferno_qwen4_hc_bench, 83-mix graph chain, Q8_0, us a mix,
// fused / unfused with its elementwise kernels, T 1 / 2 / 4 / 8 / 16):
// - early start (sm_90 on), RTX 5090: 6.86 / 7.30 / 7.60 / 9.15 / 15.4 against 18.4 / 18.6 / 18.9 /
//   19.2 / 20.8: fused up to the kernels' 16 columns.
// - no early start, RTX 3060 (28 SMs): 24.2 / 27.7 / 29.5 / 38.3 / 61.3 against 25.5 / 30.2 / 30.6
// /
//   32.0 / 38.9 (T 3 28.1 / 30.6, T 5 38.5 / 31.1): the 8- and 16-column kernels cost per column
//   on each SM, and the down grid (144 CTAs at H 2048) puts 5 on each: fused to T 4 only.
// - no early start, RTX 3090 (82 SMs, 1.8 down CTAs an SM; T 1 / 5 / 8 / 16): fused 13.9 / 21.6 /
//   21.4 / 31.9 against 18.3 / 29.7 / 32.8 / 22.8: the 16-column kernels (no occupancy bound, up to
//   161 registers) lose, so fused to T 8. RTX 4090 (128 SMs) fused 11.7 / 12.4 / 12.8 / 14.3 / 21.4
//   against the two linear() calls alone 9.5 / 11.9 / 13.8 / 17.1 / 13.8: the same line.
// The line between the two Ampere/Ada rows is the down grid's CTAs an SM, more than 2 taking the
// 3060's row.
//
// The forms round differently: the unfused one passes BF16 between its steps, the int8 one int8. A
// token's bytes must not follow the call that carries it, so a profile takes one form at every
// width where it can.
//
// A policy that admits int8 activations, and any but the invariant profile over BF16 weights: the
// int8 form where it runs, in a prompt and in a round, so that an answer's tokens have the bytes a
// prompt would give them, but for the rounding of a prompt's residual to FP16
// (qwen4_hc_half_residual). It is level with the better of the others at one column and 1.05 to 2
// times as fast from two on (decisions 162, 194 and 281 have the boards).
//
// A prompt's calls over weights it does not take, ggml's K-quants for down: the fused form where
// the tensor cores have BF16. Quadro GV100 has no tensor cores, and one form would cost its narrow
// calls or its wide ones two to fifteen times the other's time: fused to 32 columns (18 / 59 / 124
// us at 1 / 8 / 16 against 270 to 296, linear() being planned as a wide call's), unfused above.
//
// The invariant profile, by its times fused / unfused at 1, 8 and 1024 columns:
// - RTX 5090 6.9 / 12.5, 9.7 / 13.4, 208 / 281; RTX 4090 the last 293 / 406 (the unfused form took
//   15 and 4 % off the two boards' decode): fused.
// - Quadro GV100 17.7 / 93.7, 58 / 95, 4499 / 2277: no tensor cores in either form, fused for the
//   decode's sake.
// - RTX 2080 Ti 18.5 / 34.6, 65 / 36, 6566 / 678: linear() has Turing's tensor cores and the fused
//   kernels have not: unfused.
detail::Qwen4HcForm detail::qwen4_hc_form(const Qwen4HcMixWeights& weights, LinearPolicy policy,
                                          std::int32_t tokens) {
    // Another rank (Qwen3.8-Flash-Next's 320) or inject rows apart: the unfused form at any width.
    if (!qwen4_hc_takes(Qwen4HcForm::Fused, weights)) { return Qwen4HcForm::Unfused; }
    const DeviceClass& dc = device_class();
    if (invariant_routes_active()) {
        const bool linear_alone =
            dc.features.mma_tensor && !dc.features.mma_slow && !dc.features.mma_bf16_native;
        return linear_alone ? Qwen4HcForm::Unfused : Qwen4HcForm::Fused;
    }
    const auto bf16 = [](const Weight& w) {
        return weight_fmt(w, "qwen4_hc_mix", "weight") == Fmt::Bf16;
    };
    if ((allows_a8(policy) || (bf16(weights.down) && bf16(weights.up))) &&
        qwen4_hc_takes(Qwen4HcForm::Int8, weights)) {
        return Qwen4HcForm::Int8;
    }
    if (prefill_routes_active() && dc.features.mma_bf16_native) { return Qwen4HcForm::Fused; }
    constexpr int kDownCtas = (kQwen4HcRank + kQwen4HcStreams + kMRows - 1) / kMRows * kMCluster;
    int fused_max           = kQwen4HcFusedMaxTokens;
    if (!dc.features.pdl) { fused_max = kDownCtas > 2 * dc.sms ? 4 : 8; }
    if (prefill_routes_active() && !dc.features.mma_tensor) { fused_max = 32; }
    return tokens <= fused_max ? Qwen4HcForm::Fused : Qwen4HcForm::Unfused;
}

bool detail::qwen4_hc_takes(Qwen4HcForm form, const Qwen4HcMixWeights& weights) {
    if (form == Qwen4HcForm::Unfused) { return true; }
    if (weights.up.k != kQwen4HcRank || weights.inject.data != nullptr) { return false; }
    return form == Qwen4HcForm::Fused ||
           int8_mix_takes(weight_fmt(weights.down, "qwen4_hc_mix", "down"),
                          weight_fmt(weights.up, "qwen4_hc_mix", "up"));
}

bool qwen4_hc_half_residual(const Qwen4HcMixWeights& weights, LinearPolicy policy) {
    return prefill_routes_active() &&
           detail::qwen4_hc_form(weights, policy, kQwen4HcFusedMaxTokens) ==
               detail::Qwen4HcForm::Int8;
}

void qwen4_hc_mix(const Qwen4HcEntryInputs& entry, const Qwen4HcMixWeights& weights, float eps,
                  LinearPolicy policy, Qwen4HcMixOutputs& out, WorkspaceArena& workspace,
                  cudaStream_t stream) {
    detail::qwen4_hc_mix_form(detail::qwen4_hc_form(weights, policy, out.mixed.ne[1]), entry,
                              weights, eps, policy, out, workspace, stream);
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
    // Give each SM at least two blocks after sharing the block column.
    if (hidden >= 2048 && static_cast<long long>(hidden) * tokens >= 256 * device_class().wave(2)) {
        combine_streams_kernel<float>
            <<<dim3((hidden + 255u) / 256, std::min(tokens, 65535)), 256, 0, stream>>>(
                static_cast<const float*>(residual.data),
                static_cast<const __nv_bfloat16*>(block_out.data),
                static_cast<const float*>(inject.data), hidden, tokens,
                static_cast<float*>(out.data));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (hidden % 256 == 0 && tokens <= 65535 / S) {
        combine_slice_kernel<<<dim3(hidden / 256, S * tokens), 256, 0, stream>>>(
            static_cast<const float*>(residual.data),
            static_cast<const __nv_bfloat16*>(block_out.data),
            static_cast<const float*>(inject.data), hidden, static_cast<float*>(out.data));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    combine_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
        static_cast<const float*>(residual.data), static_cast<const __nv_bfloat16*>(block_out.data),
        static_cast<const float*>(inject.data), hidden, count, static_cast<float*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_hc_combine_bf16(const Tensor& residual, const Tensor& block_out, const Tensor& inject,
                           Tensor& out, cudaStream_t stream) {
    const char* op = "qwen4_hc_combine_bf16";
    need(is_bf16(block_out) && block_out.ne[2] == 1 && block_out.ne[3] == 1, op,
         "block_out must be BF16 [H, T]");
    const int hidden = block_out.ne[0], tokens = block_out.ne[1];
    const long long count = static_cast<long long>(S) * hidden * tokens;
    need(is_f32(residual) && residual.numel() == count, op, "residual must be FP32 [4H, T]");
    need(is_f32(inject) && inject.numel() == static_cast<long long>(S) * tokens, op,
         "inject must be FP32 [4, T]");
    need(is_bf16(out) && out.numel() == count, op, "out must be BF16 [4H, T]");
    need(!overlaps(out, residual) && !overlaps(out, block_out) && !overlaps(out, inject), op,
         "out must be disjoint from all inputs");
    // Four 128-thread blocks of pairs per SM amortize the four shuffles.
    // Sharing gate arithmetic saves no compulsory memory traffic. Check
    // the FP32 residual and gates, BF16 block and BF16 output together.
    const std::size_t row_bytes =
        static_cast<std::size_t>(hidden) * (S * sizeof(float) + (S + 1) * sizeof(__nv_bfloat16)) +
        S * sizeof(float);
    if (hidden >= 2048 && hidden % 2 == 0 &&
        static_cast<std::size_t>(tokens) <= class_l2_bytes(device_class()) / row_bytes &&
        static_cast<long long>(hidden) * tokens >= 256 * device_class().wave(4) &&
        (reinterpret_cast<std::uintptr_t>(residual.data) & 7u) == 0 &&
        (reinterpret_cast<std::uintptr_t>(block_out.data) & 3u) == 0 &&
        (reinterpret_cast<std::uintptr_t>(out.data) & 3u) == 0) {
        combine_carry_pairs<<<dim3((hidden / 2 + 127) / 128, std::min(tokens, 65535)), 128, 0,
                              stream>>>(static_cast<const float*>(residual.data),
                                        static_cast<const __nv_bfloat162*>(block_out.data),
                                        static_cast<const float*>(inject.data), hidden / 2, tokens,
                                        static_cast<__nv_bfloat162*>(out.data));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    combine_streams_kernel<__nv_bfloat16>
        <<<dim3((hidden + 255u) / 256, std::min(tokens, 65535)), 256, 0, stream>>>(
            static_cast<const float*>(residual.data),
            static_cast<const __nv_bfloat16*>(block_out.data),
            static_cast<const float*>(inject.data), hidden, tokens,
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
    launch_entry(e, tokens, stream);
}

} // namespace ninferno::ops
