// ninferno::ops - the Inkling 2 family's own Ops (contracts in ninferno/ops/inkling2.h). This
// first form is written for exactness and clarity: one launch per Op, FP32 arithmetic, no
// fusion. The decode-speed forms (fused prepares, a tiled attention) replace launches here only
// after the family's numerics are qualified against llama.cpp.
#include "ninferno/ops/inkling2.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/sigmoid_mul.h"

#include "core/device.h" // CUDA_CHECK
#include "core/device_class.h"
#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"
#include "ops/inkling2/prompt_attention.h"
#include "ops/moe/moe_consumer.h"
#include "ops/softmax_attention/gemma4/kv_address.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninferno::ops {
namespace {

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

void need(bool ok, const char* op, const std::string& what) {
    if (!ok) { throw std::invalid_argument(std::string(op) + ": " + what); }
}

void need_bf16(const Tensor& t, const char* op, const char* name) {
    need(t.data != nullptr && t.dtype == DType::BF16 && t.is_contiguous(), op,
         std::string(name) + " must be a contiguous BF16 tensor");
}

void need_f32(const Tensor& t, const char* op, const char* name) {
    need(t.data != nullptr && t.dtype == DType::FP32 && t.is_contiguous(), op,
         std::string(name) + " must be a contiguous FP32 tensor");
}

// ---------------------------------------------------------------------------------------------
// depth mix

struct MixParams {
    const __nv_bfloat16* states[kInkling2MaxMixStates];
    __nv_bfloat16* out[kInkling2MaxMixQueries];
    const float* query;
    int count, queries, hidden;
};

constexpr int kMixThreads = 256;
constexpr int kMixSums    = kInkling2MaxMixStates * (kInkling2MaxMixQueries + 1);

// One query, nine 256-channel chunks. Stage the two live sums of each
// chunk consecutively. Fold the eight warp contributions in warp order.
template <int Live>
__global__ void depth_short_sums(MixParams p, float* part) {
    __shared__ float halves[8][2 * Live];
    constexpr int Chunks = 9;
    const int tid = threadIdx.x, h = blockIdx.x * kMixThreads + tid;
    const int t = blockIdx.y, lane = tid % 32, warp = tid / 32;
    const float q = p.query[h];
    float x[Live];
#pragma unroll
    for (int s = 0; s < Live; ++s) {
        x[s] = s < p.count ? bf(p.states[s], t * p.hidden + h) : 0.0F;
    }
#pragma unroll
    for (int s = 0; s < Live; ++s) {
        const float sq = warp_sum(x[s] * x[s]), dot = warp_sum(x[s] * q);
        if (lane == 0) {
            halves[warp][s]        = sq;
            halves[warp][Live + s] = dot;
        }
    }
    __syncthreads();
    if (tid < 2 * Live) {
        float v = 0.0F;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += halves[w][tid];
        part[(t * Chunks + blockIdx.x) * 2 * Live + tid] = v;
    }
}

// One warp gathers two, four or eight chunks per iteration. A packet holds
// squares then dots, each padded to N lanes. The shuffle reconstructs
// each state's original sequence of nine additions.
template <int Live>
__global__ void depth_short_out(MixParams p, const float* part) {
    constexpr int Chunks = 9, Pitch = 2 * Live, Stride = Live;
    constexpr int N = Live == 6 ? 8 : Live, Steps = 32 / (2 * N);
    constexpr int Groups = (Chunks + Steps - 1) / Steps;
    __shared__ float factor[Live];
    const int t = blockIdx.y, tid = threadIdx.x;
    const int row = t * p.hidden + blockIdx.x * kMixThreads + tid;
    float x[Live];
#pragma unroll
    for (int s = 0; s < Live; ++s) x[s] = s < p.count ? bf(p.states[s], row) : 0.0F;
    if (tid < 32) {
        const float* src = part + t * Chunks * Pitch;
        const int slot   = tid % (2 * N);
        const int off    = slot % N + (slot >= N ? Stride : 0);
        float v[Groups];
#pragma unroll
        for (int i = 0; i < Groups; ++i) {
            const int c = i * Steps + tid / (2 * N);
            v[i]        = c < Chunks && slot % N < Live ? src[c * Pitch + off] : 0.0F;
        }
        float sum = 0.0F;
#pragma unroll
        for (int i = 0; i < Chunks; ++i) {
            sum += __shfl_sync(0xffffffffU, v[i / Steps], slot + (i % Steps) * (2 * N));
        }
        const float dot   = __shfl_sync(0xffffffffU, sum, (tid + N) & 31);
        const float inv   = tid < p.count ? rsqrtf(sum / p.hidden + 1e-6F) : 0.0F;
        const float score = tid < p.count ? dot * inv * rsqrtf(float(p.hidden)) : -INFINITY;
        float m           = score;
#pragma unroll
        for (int off = (Live == 2 ? 1 : Live == 4 ? 2 : 4); off; off >>= 1)
            m = fmaxf(m, __shfl_xor_sync(0xffffffffU, m, off));
        const float e = tid < p.count ? expf(score - m) : 0.0F;
        float z       = 0.0F;
#pragma unroll
        for (int s = 0; s < Live; ++s) z += __shfl_sync(0xffffffffU, e, s);
        if (tid < Live) factor[tid] = tid < p.count ? e / z * inv : 0.0F;
    }
    __syncthreads();
    float a = 0.0F;
#pragma unroll
    for (int s = 0; s < Live; ++s) a += factor[s] * x[s];
    p.out[0][row] = __float2bfloat16(__fadd_rn(a, 0.0F));
}

// A warp reduces one 256-channel partial at a time. Use the same XOR
// trees and the same order within and between chunks as the two-stage mix.
template <int S, int Block>
__global__ void depth_mix_token_kernel(MixParams p, int chunks) {
    __shared__ float2 parts[S * 12];
    __shared__ float weight[S];
    const int lane  = threadIdx.x % 32;
    const auto base = static_cast<std::int64_t>(blockIdx.x) * p.hidden;
    for (int i = threadIdx.x / 32; i < p.count * chunks; i += Block / 32) {
        const int st = i / chunks, c = i % chunks;
        const int start = c * kMixThreads + lane;
        const auto* x   = p.states[st] + base;
        float square = 0, dot = 0;
#pragma unroll
        for (int w = 0; w < kMixThreads / 32; ++w) {
            const int h   = start + w * 32;
            const float a = bf(x, h), q = p.query[h];
            square += warp_sum(a * a);
            dot += warp_sum(a * q);
        }
        if (lane == 0) parts[i] = {square, dot};
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        float square = 0, dot = 0;
        if (lane < p.count) {
            for (int i = 0; i < chunks; ++i) {
                const auto v = parts[lane * chunks + i];
                square += v.x;
                dot += v.y;
            }
        }
        const float inv = rsqrtf(square / p.hidden + 1e-6F);
        const float score =
            lane < p.count ? dot * inv * rsqrtf(static_cast<float>(p.hidden)) : -INFINITY;
        const float maximum = warp_max(score);
        const float e       = lane < p.count ? expf(score - maximum) : 0.0F;
        float z             = 0;
#pragma unroll
        for (int st = 0; st < S; ++st) z += __shfl_sync(0xffffffffU, e, st);
        if (lane < p.count) weight[lane] = e / z * inv;
    }
    __syncthreads();
    for (int h = threadIdx.x; h < p.hidden; h += Block) {
        float sum = 0;
#pragma unroll
        for (int st = 0; st < S; ++st)
            if (st < p.count) sum += weight[st] * bf(p.states[st], base + h);
        p.out[0][base + h] = __float2bfloat16(sum);
    }
}

// Whole-token mix. Keep the 256-channel sum boundaries and the
// eight-warp addition order, even when distributing over more warps.
template <int Live, int Q>
__global__ void depth_resident_kernel(const __grid_constant__ MixParams p) {
    constexpr int Threads = 384, H = 2304, Rows = H / Threads, Fields = Live * (1 + Q);
    static_assert(H % Threads == 0);
    constexpr int Pitch = Fields | 1;
    __shared__ float field[H / 32][Pitch], factor[Q][Live];
    const int tid = threadIdx.x, lane = tid % 32;
    const auto offset = std::int64_t(blockIdx.x) * H;
    float x[Rows][Live];
#pragma unroll
    for (int i = 0; i < Rows; i++) {
        const int col = tid + i * Threads;
        float q[Q];
#pragma unroll
        for (int j = 0; j < Q; j++) q[j] = p.query[col + j * H];
#pragma unroll
        for (int st = 0; st < Live; st++) {
            const float a  = st < p.count ? bf(p.states[st], offset + col) : 0.f;
            x[i][st]       = a;
            const float sq = warp_sum(a * a);
            if (lane == 0) field[col / 32][st] = sq;
#pragma unroll
            for (int j = 0; j < Q; j++) {
                const float dot = warp_sum(a * q[j]);
                if (lane == 0) field[col / 32][st + (j + 1) * Live] = dot;
            }
        }
    }
    __syncthreads();
    if (tid < 9 * Fields) {
        const int c = tid / Fields, which = tid % Fields;
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) sum += field[c * 8 + w][which];
        field[c * 8][which] = sum;
    }
    __syncthreads();
    if (tid < 32 * Q) {
        const int q = tid / 32;
        float sq = 0.f, dot = 0.f;
        if (lane < p.count) {
#pragma unroll
            for (int c = 0; c < 9; c++) {
                sq += field[c * 8][lane];
                dot += field[c * 8][(q + 1) * Live + lane];
            }
        }
        const float inv   = rsqrtf(sq / p.hidden + 1.e-6f);
        const float score = lane < p.count ? dot * inv * rsqrtf(float(p.hidden)) : -INFINITY;
        const float top   = warp_max(score);
        const float e     = lane < p.count ? expf(score - top) : 0.f;
        float z           = 0.f;
#pragma unroll
        for (int j = 0; j < Live; j++) z += __shfl_sync(0xffffffffU, e, j);
        if (lane < Live) factor[q][lane] = lane < p.count ? e / z * inv : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < Q; q++) {
#pragma unroll
        for (int row = 0; row < Rows; row++) {
            float y = 0.f;
#pragma unroll
            for (int j = 0; j < Live; j++) { y += factor[q][j] * x[row][j]; }
            y                                      = __fadd_rn(y, 0.f);
            p.out[q][offset + row * Threads + tid] = __float2bfloat16(y);
        }
    }
}

// Two kernels, a block a chunk of kMixThreads channels a token (9 blocks a token at H 2304, where
// one block a token took 9.8 us a call on the RTX 4090: its loop over H waited on the loads one
// after another). The first gathers every sum the weights need over its chunk (each state's sum of
// squares, its dot with every query) into `part`; the second adds the chunks' sums, takes the
// softmax, and writes its chunk of every output.
// Allocate shared storage in each entry point. Function-local shared variables
// can make nvlink charge unrelated static storage to these kernels under RDC.
template <int S, int Q>
__device__ __forceinline__ void mix_sums(const MixParams& p, float* part,
                                         float (*warp_part)[S * (Q + 1)]) {
    constexpr int kLive  = S * (Q + 1);
    constexpr int kWarps = kMixThreads / 32;
    const int chunk = blockIdx.x, chunks = gridDim.x, t = blockIdx.y;
    const int h             = chunk * kMixThreads + threadIdx.x;
    const std::int64_t base = static_cast<std::int64_t>(t) * p.hidden;
    float acc[kLive];
#pragma unroll
    for (int i = 0; i < kLive; ++i) { acc[i] = 0.0F; }
    if (h < p.hidden) {
        float qv[Q];
#pragma unroll
        for (int r = 0; r < Q; ++r) {
            qv[r] = r < p.queries ? p.query[static_cast<std::int64_t>(r) * p.hidden + h] : 0.0F;
        }
#pragma unroll
        for (int st = 0; st < S; ++st) {
            if (st < p.count) {
                const float x = bf(p.states[st], base + h);
                acc[st]       = x * x;
#pragma unroll
                for (int r = 0; r < Q; ++r) { acc[S + r * S + st] = x * qv[r]; }
            }
        }
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int i = 0; i < kLive; ++i) {
        const float v = warp_sum(acc[i]);
        if (lane == 0) { warp_part[warp][i] = v; }
    }
    __syncthreads();
    // Keep the full scratch pitch. The output stage reads all slots, so give
    // even the skipped states and queries defined zero values.
    if (threadIdx.x < kMixSums) {
        const int group = threadIdx.x / kInkling2MaxMixStates,
                  st    = threadIdx.x % kInkling2MaxMixStates;
        float sum       = 0.0F;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (group <= Q && st < S) { sum += warp_part[w][group * S + st]; }
        }
        part[(static_cast<std::int64_t>(t) * chunks + chunk) * kMixSums + threadIdx.x] = sum;
    }
}

template <int Live>
__device__ __forceinline__ void mix_out(const MixParams& p, const float* part, float* total,
                                        float (*weight)[Live]) {
    constexpr int S = kInkling2MaxMixStates;
    const int chunk = blockIdx.x, chunks = gridDim.x, t = blockIdx.y;
    if (threadIdx.x < kMixSums) {
        float sum = 0.0F;
        for (int c = 0; c < chunks; ++c) {
            sum += part[(static_cast<std::int64_t>(t) * chunks + c) * kMixSums + threadIdx.x];
        }
        total[threadIdx.x] = sum;
    }
    __syncthreads();
    // One warp per query, one lane per state. The denominator is still
    // accumulated in state order so the final BF16 output stays bit exact.
    const int query = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (query < p.queries) {
        const float scale = rsqrtf(static_cast<float>(p.hidden));
        const float inv   = lane < p.count ? rsqrtf(total[lane] / p.hidden + 1e-6F) : 0.0F;
        const float score = lane < p.count ? total[S + query * S + lane] * inv * scale : -INFINITY;
        const float m     = warp_max(score);
        const float e     = lane < p.count ? expf(score - m) : 0.0F;
        float z           = 0.0F;
#pragma unroll
        for (int st = 0; st < Live; ++st) { z += __shfl_sync(0xffffffffU, e, st); }
        if (lane < Live) { weight[query][lane] = lane < p.count ? e / z * inv : 0.0F; }
    }
    __syncthreads();
    const int h = chunk * kMixThreads + threadIdx.x;
    if (h >= p.hidden) { return; }
    const std::int64_t base = static_cast<std::int64_t>(t) * p.hidden;
    float x[Live];
#pragma unroll
    for (int st = 0; st < Live; ++st) { x[st] = st < p.count ? bf(p.states[st], base + h) : 0.0F; }
    for (int r = 0; r < p.queries; ++r) {
        float a = 0.0F;
#pragma unroll
        for (int st = 0; st < Live; ++st) { a += weight[r][st] * x[st]; }
        // Trailing zero-weight terms are all +0. Keep one for the sign of a
        // rounded negative zero in the last live state.
        if constexpr (Live < S) { a = __fadd_rn(a, 0.0F); }
        p.out[r][base + h] = __float2bfloat16(a);
    }
}

template <int S, int Q>
__global__ void depth_mix_sums_kernel(MixParams p, float* part) {
    __shared__ float partial[kMixThreads / 32][S * (Q + 1)];
    mix_sums<S, Q>(p, part, partial);
}

template <int Live>
__global__ void depth_mix_out_kernel(MixParams p, const float* part) {
    __shared__ float total[kMixSums], weight[kInkling2MaxMixQueries][Live];
    mix_out<Live>(p, part, total, weight);
}

// Independent CTAs consume the same two-stage partial format. Axis z is
// uniform within a block, including every shuffle and barrier.
template <int Q>
__global__ void depth_pair_sums_kernel(const __grid_constant__ MixParams msg,
                                       const __grid_constant__ MixParams attn, float* part,
                                       float* other) {
    if (blockIdx.z) {
        __shared__ float partial[kMixThreads / 32][4 * (Q + 1)];
        mix_sums<4, Q>(attn, other, partial);
    } else {
        __shared__ float partial[kMixThreads / 32][2 * (4 + 1)];
        mix_sums<2, 4>(msg, part, partial);
    }
}

// A paired grid has at most nine chunks. In the first warp each group
// sums the same state across chunks. Group zero provides square sums
// to the query groups. The other warps can fetch the inputs in parallel.
template <int Live, int Q>
__device__ __forceinline__ void pair_out(const MixParams& p, const float* part,
                                         float (*weight)[Live]) {
    static_assert((Q + 1) * Live <= 32 && (Live == 2 || Live == 4));
    const int tid = threadIdx.x, chunks = gridDim.x, t = blockIdx.y;
    const int h = t * p.hidden + blockIdx.x * kMixThreads + tid;
    float x[Live];
#pragma unroll
    for (int s = 0; s < Live; ++s) x[s] = s < p.count ? bf(p.states[s], h) : 0.0F;
    if (tid < 32) {
        const int group = tid / Live, st = tid % Live;
        const float* src = part + t * chunks * kMixSums;
        float sum        = 0.0F;
#pragma unroll
        for (int c = 0; c < 9; ++c) {
            if (c < chunks && group <= Q)
                sum += src[c * kMixSums + group * kInkling2MaxMixStates + st];
        }
        const float sq    = __shfl_sync(0xffffffffU, sum, st);
        const float scale = rsqrtf(float(p.hidden));
        const float inv   = st < p.count ? rsqrtf(sq / p.hidden + 1e-6F) : 0.0F;
        const float score = st < p.count ? sum * inv * scale : -INFINITY;
        float m           = score;
#pragma unroll
        for (int d = Live / 2; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffU, m, d));
        const float e = st < p.count ? expf(score - m) : 0.0F;
        float z       = 0.0F;
#pragma unroll
        for (int s = 0; s < Live; ++s) z += __shfl_sync(0xffffffffU, e, s, Live);
        if (group > 0 && group <= Q) weight[group - 1][st] = st < p.count ? e / z * inv : 0.0F;
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        if (q < p.queries) {
            float v = 0.0F;
#pragma unroll
            for (int s = 0; s < Live; ++s) v += weight[q][s] * x[s];
            p.out[q][h] = __float2bfloat16(__fadd_rn(v, 0.0F));
        }
    }
}

// An independent request can also use the paired warp gather
// when all nine scratch chunks are present and full.
template <int Live>
__global__ void depth_gather_kernel(const __grid_constant__ MixParams p, const float* part) {
    __shared__ float weight[kInkling2MaxMixQueries][Live];
    pair_out<Live, kInkling2MaxMixQueries>(p, part, weight);
}

__global__ void depth_pair_out_kernel(const __grid_constant__ MixParams msg,
                                      const __grid_constant__ MixParams attn, const float* part,
                                      const float* other) {
    if (blockIdx.z) {
        __shared__ float weight[3][4];
        pair_out<4, 3>(attn, other, weight);
    } else {
        __shared__ float weight[4][2];
        pair_out<2, 4>(msg, part, weight);
    }
}

// ---------------------------------------------------------------------------------------------
// short convolution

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

// Eight warps filter 32 tokens in place, four consecutive samples per lane.
__global__ void conv_frame_kernel(__nv_bfloat16* data, const float* w, Inkling2ConvState st,
                                  int channels, int tokens, float scale) {
    constexpr int Cols = 32, Team = 8, Step = 4, strip = Team * Step;
    const int b = blockIdx.y, t = threadIdx.x / Cols, lane = threadIdx.x % Cols;
    const int c = blockIdx.x * Cols + lane;
    const ConvRing ring(st, b, tokens);
    const auto offset = std::int64_t(b) * tokens * channels + c;
    const float w0 = w[4 * c], w1 = w[4 * c + 1], w2 = w[4 * c + 2], w3 = w[4 * c + 3];
    // Exchange the tail of each time group, keeping all other values local.
    __shared__ float edge[3 * (Team + 1)][Cols];
    if (t < 3) edge[t][lane] = ring.read(t - 3, c);
    for (int start = 0;; start += strip) {
        const int row = start + t * Step;
        float x[Step];
#pragma unroll
        for (int i = 0; i < Step; i++) {
            const int pos = row + i;
            x[i]          = pos < tokens ? bf(data, offset + std::int64_t(pos) * channels) : 0.f;
            if (i > 0) edge[3 * t + 2 + i][lane] = x[i];
        }
        __syncthreads();
        float u0 = edge[3 * t][lane], u1 = edge[3 * t + 1][lane], u2 = edge[3 * t + 2][lane];
#pragma unroll
        for (int i = 0; i < Step; ++i) {
            const int pos = row + i;
            if (pos >= tokens) break;
            const float v                               = x[i];
            const float y                               = v + w0 * u0 + w1 * u1 + w2 * u2 + w3 * v;
            data[offset + std::int64_t(pos) * channels] = __float2bfloat16(y * scale);
            if (ring.whole ? pos < ring.stored : pos >= tokens - 3) ring.write(pos, c, v);
            u0 = u1;
            u1 = u2;
            u2 = v;
        }
        if (tokens - start <= strip) break;
        const float carry = t < 3 ? edge[3 * Team + t][lane] : 0.f;
        __syncthreads();
        if (t < 3) edge[t][lane] = carry;
    }
}

struct ExpertFilter {
    Inkling2ConvState state;
    const float* weight;
    const __nv_bfloat16* residual;
    __nv_bfloat16* out;
    float scale;
    int tokens;
};

// A warp owns 64 channels of one token, a block their history for the call.
// Keep both BF16 boundaries of the separate Store and convolution.
template <bool Window>
__global__ void expert_filter_kernel(detail::moe::CombineArgs a, ExpertFilter p) {
    constexpr int width = 64;
    __shared__ float input[Window ? 19 : 8][width];
    const int t = threadIdx.x / 32, lane = 2 * (threadIdx.x % 32);
    const int b = blockIdx.y, c = blockIdx.x * width + lane;
    const int token   = b * p.tokens + t;
    const auto offset = static_cast<std::int64_t>(token) * a.hidden + c;
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const ConvRing ring(p.state, b, p.tokens);
    float4 coeff[2];
    float residual[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        coeff[j]    = reinterpret_cast<const float4*>(p.weight)[c + j];
        residual[j] = bf(p.residual, offset + j);
    }
    // For longer calls stage all three history pairs alongside the rank
    // loads. The same barrier will protect reads of both the halo and
    // the gathered rows, even when the tail overwrites the entry ring.
    constexpr int halo = Window ? 3 : 0;
    if constexpr (Window) {
        if (t < halo) {
            input[t][lane]     = ring.read(t - halo, c);
            input[t][lane + 1] = ring.read(t - halo, c + 1);
        }
    }
    int slot[8];
    float weight[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        slot[i]   = a.slot_of[8 * token + i];
        weight[i] = a.weights[8 * token + i];
    }
    const auto* y = static_cast<const __nv_bfloat16*>(a.y);
    __nv_bfloat162 raw[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        raw[i] = *reinterpret_cast<const __nv_bfloat162*>(
            y + static_cast<std::int64_t>(slot[i]) * a.hidden + c);
    }
    float2 sum{};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const auto v = __bfloat1622float2(raw[i]);
        sum.x        = fmaf(weight[i], v.x, sum.x);
        sum.y        = fmaf(weight[i], v.y, sum.y);
    }
    const float2 pair  = __bfloat1622float2(__floats2bfloat162_rn(sum.x, sum.y));
    input[halo + t][lane]     = pair.x;
    input[halo + t][lane + 1] = pair.y;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const auto w  = coeff[j];
        const float x = j ? pair.y : pair.x;
        float prev[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int u = t + i - 3;
            if constexpr (Window)
                prev[i] = input[t + i][lane + j];
            else
                prev[i] = u < 0 ? ring.read(u, c + j) : input[u][lane + j];
        }
        const float z     = x + w.x * prev[0] + w.y * prev[1] + w.z * prev[2] + w.w * x;
        const auto v      = __float2bfloat16(z * p.scale);
        p.out[offset + j] = __float2bfloat16(residual[j] + __bfloat162float(v));
    }
    // A four-row ring can wrap onto history another warp is still reading.
    if (!Window && !ring.whole) __syncthreads();
    if (ring.whole ? t < ring.stored : t >= p.tokens - 3) {
        ring.write(t, c, pair.x);
        ring.write(t, c + 1, pair.y);
    }
    if (!Window && !ring.whole && p.tokens == 2 && t == 0) {
        ring.write(-1, c, ring.read(-1, c));
        ring.write(-1, c + 1, ring.read(-1, c + 1));
    }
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

// Every sample reads its four causal inputs before any sample
// can overwrite a raw value or a wrapped history entry.
__global__ void conv_parallel_kernel(ConvPlane key, ConvPlane value, int channels, int tokens,
                                     int heads, float scale) {
    const auto p = blockIdx.z == 0 ? key : value;
    const int b = blockIdx.y, c = blockIdx.x * 32 + threadIdx.x % 32;
    const int t    = threadIdx.x / 32;
    const int head = c / (channels / heads);
    const ConvRing ring(p.state, b, tokens);
    const auto token = std::int64_t(b) * tokens + t;
    const auto q     = (token * heads + head) * 4;
    float tap[4], raw[4], w[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        tap[j] = bf(p.taps, q + j);
        w[j]   = p.weight[4 * c + j];
        raw[j] = t >= 3 - j ? bf(p.data, (token + j - 3) * channels + c) : ring.read(t + j - 3, c);
    }
    __syncthreads();
    const float u0 = raw[0], u1 = raw[1], u2 = raw[2], x = raw[3];
    float y = x + w[0] * u0 + w[1] * u1 + w[2] * u2 + w[3] * x;
    y += tap[0] * x + tap[1] * u2 + tap[2] * u1 + tap[3] * u0;
    p.data[token * channels + c] = __float2bfloat16(y * scale);
    if (ring.whole ? t < ring.stored : t >= tokens - 3) ring.write(t, c, x);
}

template <int Step, bool Dynamic>
__global__ void conv_pair_kernel(ConvPlane key, ConvPlane value, int channels, int tokens,
                                 int heads, float scale) {
    const auto p = blockIdx.z == 0 ? key : value;
    apply_conv<Step, Dynamic, false>(p.data, p.weight, p.taps, heads, p.state, p.data, channels,
                                     tokens, scale, nullptr);
}

// ---------------------------------------------------------------------------------------------
// controller, norm pair

__global__ void control_packet_kernel(const __nv_bfloat162* cur, const __nv_bfloat162* msg,
                                      const __nv_bfloat162* gain, const __nv_bfloat162* forget,
                                      __nv_bfloat162* out, std::int64_t pairs) {
    const std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    if (i >= pairs) return;
    const auto x = __bfloat1622float2(cur[i]);
    const auto v = __bfloat1622float2(msg[i]);
    const auto u = __bfloat1622float2(gain[i]);
    const auto z = __bfloat1622float2(forget[i]);
    out[i]       = __floats2bfloat162_rn(x.x - tanhf(z.x) * x.x + tanhf(u.x) * v.x,
                                         x.y - tanhf(z.y) * x.y + tanhf(u.y) * v.y);
}

__global__ void control_kernel(const __nv_bfloat16* cur, const __nv_bfloat16* msg,
                               const __nv_bfloat16* gain, const __nv_bfloat16* forget,
                               __nv_bfloat16* out, std::int64_t n) {
    const std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    if (i >= n) { return; }
    const float c = bf(cur, i);
    out[i] = __float2bfloat16(c - tanhf(bf(forget, i)) * c + tanhf(bf(gain, i)) * bf(msg, i));
}

// Keep each lane's strided values in registers through the reduction. Both the
// per-lane and the block sum use the same order as the streaming path.
constexpr int kNormThreads = 256;
constexpr int kFullPairItems = 9;

// Full controller rows have a private set of eight warp sums. Nothing
// reads it before the reduction, so only the publication needs a barrier.
// Keep the original accumulation order even when copying the row.
template <int Items>
__device__ __forceinline__ float norm_pair_sum(float v, float* scratch) {
    if constexpr (Items != kFullPairItems) return block_sum(v, scratch);
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) scratch[threadIdx.x / 32] = v;
    __syncthreads();
    float total = 0;
#pragma unroll
    for (int w = 0; w < kNormThreads / 32; ++w) total += scratch[w];
    return total;
}

template <int kNormItems>
__global__ void norm_pair_resident_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b,
                                          __nv_bfloat16* out, int width) {
    constexpr bool full = kNormItems == kFullPairItems;
    const int hidden    = full ? kNormItems * kNormThreads : width;
    __shared__ __align__(kNormItems == kFullPairItems ? 16 : 4) float scratch[kNormThreads / 32];
    const std::int64_t t = blockIdx.y;
    const int half       = blockIdx.x;
    const auto* x        = (half ? b : a) + t * hidden;
    float values[kNormItems];
    float sq = 0;
#pragma unroll
    for (int i = 0; i < kNormItems; ++i) {
        const int h = threadIdx.x + i * kNormThreads;
        values[i]   = h < hidden ? bf(x, h) : 0.0F;
        sq += values[i] * values[i];
    }
    const float inv = rsqrtf(norm_pair_sum<kNormItems>(sq, scratch) / hidden + 1e-6F);
#pragma unroll
    for (int i = 0; i < kNormItems; ++i) {
        const int h = threadIdx.x + i * kNormThreads;
        if (h < hidden) {
            out[t * 2 * hidden + half * hidden + h] = __float2bfloat16(values[i] * inv);
        }
    }
}

// Each lane represents two adjacent scalar lanes. XOR 16..2 becomes
// XOR 8..1, then the channels meet for the last addition.
template <int Items>
__global__ void norm_pair_packets_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b,
                                         __nv_bfloat16* dest, int hidden) {
    const std::int64_t t = blockIdx.y;
    const int half       = blockIdx.x;
    const auto* in       = reinterpret_cast<const __nv_bfloat162*>((half ? b : a) + t * hidden);
    auto* out            = reinterpret_cast<__nv_bfloat162*>(dest + (2 * t + half) * hidden);
    __shared__ float sums[8];
    float2 values[Items];
    float lo = 0, hi = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int c = threadIdx.x + 128 * j;
        float2 v    = make_float2(0, 0);
        if (c < hidden / 2) v = __bfloat1622float2(in[c]);
        values[j] = v;
        lo += v.x * v.x;
        hi += v.y * v.y;
    }
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) {
        lo += __shfl_xor_sync(0xffffffffU, lo, d, 16);
        hi += __shfl_xor_sync(0xffffffffU, hi, d, 16);
    }
    if (threadIdx.x % 16 == 0) sums[threadIdx.x / 16] = lo + hi;
    __syncthreads();
    float sq = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) sq += sums[j];
    const float inv = rsqrtf(sq / hidden + 1e-6F);
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int c = threadIdx.x + 128 * j;
        if (c >= hidden / 2) continue;
        const auto v = __floats2bfloat162_rn(values[j].x * inv, values[j].y * inv);
        out[c]       = v;
    }
}


struct ControllerNorm {
    const __nv_bfloat162 *cur, *msg, *gain, *forget, *weight;
    __nv_bfloat162* out;
};

template <int Block, int Passes, bool FourTerms>
__global__ void controller_norm_kernel(ControllerNorm first, ControllerNorm second,
                                       ControllerNorm third, int d, float eps) {
    const auto p    = blockIdx.y == 0 ? first : blockIdx.y == 1 ? second : third;
    const int pairs = d / 2;
    const auto base = static_cast<std::int64_t>(blockIdx.x) * pairs;
    __nv_bfloat162 values[Passes], weights[Passes];
    float sum = 0;
#pragma unroll
    for (int j = 0; j < Passes; ++j) {
        const int i = threadIdx.x + j * Block;
        if (i >= pairs) continue;
        const auto at = base + i;
        const auto a = __bfloat1622float2(p.cur[at]), b = __bfloat1622float2(p.msg[at]),
                   g = __bfloat1622float2(p.gain[at]), f = __bfloat1622float2(p.forget[at]);
        values[j]      = __floats2bfloat162_rn(a.x - tanhf(f.x) * a.x + tanhf(g.x) * b.x,
                                               a.y - tanhf(f.y) * a.y + tanhf(g.y) * b.y);
        weights[j]     = p.weight[i];
        const float2 v = __bfloat1622float2(values[j]);
        if constexpr (FourTerms)
            sum = sum + v.x * v.x + v.y * v.y;
        else
            sum += v.x * v.x + v.y * v.y;
    }
    __shared__ float warps[Block / 32];
    __shared__ float inv;
    const float total = block_reduce_sum<Block>(sum, warps);
    if (threadIdx.x == 0) inv = rsqrtf(total / static_cast<float>(d) + eps);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Passes; ++j) {
        const int i = threadIdx.x + j * Block;
        if (i >= pairs) continue;
        const float2 v = __bfloat1622float2(values[j]), w = __bfloat1622float2(weights[j]);
        p.out[base + i] = __floats2bfloat162_rn(v.x * inv * w.x, v.y * inv * w.y);
    }
}

struct ControllerPairs {
    const __nv_bfloat16* cur[3];
    const __nv_bfloat16* msg[3];
    __nv_bfloat16* out[3];
};

template <int Items, bool Common>
__global__ void controller_pairs_kernel(ControllerPairs p, int width) {
    constexpr int threads = kNormThreads;
    const int hidden      = Items == kFullPairItems ? Items * threads : width;
    __shared__ __align__(Items == kFullPairItems ? 16 : 4) float scratch[threads / 32];
    const std::int64_t t = blockIdx.x;
    const int plane      = blockIdx.y;
    const bool message   = Common ? plane != 0 : plane % 2 != 0;
    const int i          = Common ? (message ? plane - 1 : 0) : plane / 2;
    const auto* msg      = i == 0 ? p.msg[0] : i == 1 ? p.msg[1] : p.msg[2];
    const auto* cur      = i == 0 ? p.cur[0] : i == 1 ? p.cur[1] : p.cur[2];
    auto* out            = i == 0 ? p.out[0] : i == 1 ? p.out[1] : p.out[2];
    const auto* x        = (message ? msg : cur) + t * hidden;
    float values[Items];
    float sum = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int h = threadIdx.x + j * threads;
        values[j]   = h < hidden ? bf(x, h) : 0.0F;
        sum += values[j] * values[j];
    }
    const float inv = rsqrtf(norm_pair_sum<Items>(sum, scratch) / hidden + 1e-6F);
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int h = threadIdx.x + j * threads;
        if (h >= hidden) continue;
        const auto v   = __float2bfloat16(values[j] * inv);
        const auto dst = (2 * t + int(message)) * hidden + h;
        out[dst]       = v;
        if (Common && !message) {
            p.out[1][dst] = v;
            p.out[2][dst] = v;
        }
    }
}

// One block a half (cur, message) of a token: the two norms in parallel.
__global__ void norm_pair_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out,
                                 int hidden) {
    __shared__ float scratch[32];
    const std::int64_t t   = blockIdx.y;
    const int half         = blockIdx.x;
    const __nv_bfloat16* x = (half ? b : a) + t * hidden;
    float sq               = 0;
    for (int h = threadIdx.x; h < hidden; h += blockDim.x) { sq += bf(x, h) * bf(x, h); }
    const float inv = rsqrtf(block_sum(sq, scratch) / hidden + 1e-6F);
    for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
        out[t * 2 * hidden + half * hidden + h] = __float2bfloat16(bf(x, h) * inv);
    }
}

// ---------------------------------------------------------------------------------------------
// attention prepare: one warp a head row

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

// One block owns the consecutive inputs of one K or V head. Q and relative
// stripes have no dependency on that state and run alongside the filters.
template <int Step>
__global__ void conv_prepare_kernel(const __grid_constant__ StripeParams p, ConvPlane key,
                                    ConvPlane value, int tokens, float scale) {
    // Issue the longer K/V work for every sequence before the short stripes.
    const int block = int(blockIdx.y * gridDim.x + blockIdx.x);
    const int other = block - 2 * p.kv_heads * int(gridDim.y);
    if (other >= 0) {
        const int stripes = (2 * p.q_heads + 3) / 4;
        const int t       = other / stripes;
        const int i       = (other % stripes) * 4 + (threadIdx.x >> 5);
        const int row     = i < p.q_heads ? i : i + 2 * p.kv_heads;
        prepare_stripe<true>(p, row, t);
        return;
    }
    const int sequence = block / (2 * p.kv_heads);
    const int row      = block % (2 * p.kv_heads);
    const bool v       = row >= p.kv_heads;
    const int head     = row - (v ? p.kv_heads : 0);
    const auto plane   = v ? value : key;
    __shared__ float part[Step * 128];
    apply_conv<Step, false>(plane.data, plane.weight, nullptr, 1, plane.state, plane.data,
                            p.kv_heads * 128, tokens, scale, nullptr, part, head, sequence);
    __syncthreads();
    // Recreate the 4 x 32 per-lane sum and XOR tree of prepare_stripes_kernel.
#pragma unroll
    for (int j = 0; j < Step; j += 4) {
        const int t = j + (threadIdx.x >> 5);
        if (t < tokens)
            prepare_stripe<true>(p, p.q_heads + row, sequence * tokens + t, part + t * 128,
                                 sequence);
    }
}

__global__ void prepare_kernel(PrepareParams p) {
    const int t = blockIdx.y, row = blockIdx.x, lane = threadIdx.x;
    const int rows_q = p.q_heads, rows_k = p.kv_heads;
    float tau = 1.0F;
    if (p.full) {
        const float pos = static_cast<float>(p.positions[t]) + 1.0F;
        tau             = 1.0F + p.alpha * logf(fmaxf(1.0F, pos / p.floor));
    }
    __nv_bfloat16* x;
    const float* scale = nullptr;
    int n;
    float clip = 0, post = 1.0F;
    bool rms = false;
    if (row < rows_q) {
        x     = p.q + (static_cast<std::int64_t>(t) * rows_q + row) * p.d;
        scale = p.q_clip + static_cast<std::int64_t>(row) * p.d;
        n = p.d, clip = p.qk_clip, post = tau;
    } else if (row < rows_q + rows_k) {
        x = p.k + (static_cast<std::int64_t>(t) * rows_k + (row - rows_q)) * p.d;
        n = p.d, clip = p.qk_clip;
    } else if (row < rows_q + 2 * rows_k) {
        x = p.v + (static_cast<std::int64_t>(t) * rows_k + (row - rows_q - rows_k)) * p.d;
        n = p.d, rms = true;
    } else {
        const int h = row - rows_q - 2 * rows_k;
        x           = p.r + (static_cast<std::int64_t>(t) * rows_q + h) * p.dr;
        scale       = p.rel_clip + static_cast<std::int64_t>(h) * p.dr;
        n = p.dr, clip = p.rel_clip_value, post = tau;
    }
    float vals[8]; // n <= 256
    float sq = 0;
    for (int j = 0; j < 8; ++j) {
        const int i = lane + 32 * j;
        float value = 0;
        if (i < n) { value = __bfloat162float(x[i]) * (scale ? scale[i] : 1.0F); }
        vals[j] = value;
        sq += value * value;
    }
    sq            = warp_sum(sq);
    const float f = rms ? rsqrtf(sq / n + p.eps) : clip / fmaxf(sqrtf(sq), clip) * post;
    for (int j = 0; j < 8; ++j) {
        const int i = lane + 32 * j;
        if (i < n) { x[i] = __float2bfloat16(vals[j] * f); }
    }
}

// ---------------------------------------------------------------------------------------------
// attention: a block a (KV group, query column, key split); the group's query heads share each
// key and value row; a second kernel joins the splits (flash decoding)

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

// One warp a (head, column): the splits' partials and the sink.
__global__ void attention_join_kernel(AttnParams p) {
    const int h = blockIdx.x, col = p.first + blockIdx.y, lane = threadIdx.x, i = 4 * lane;
    const std::int64_t qh = static_cast<std::int64_t>(col) * p.q_heads + h;
    const float* part     = p.part + qh * p.splits * kAttnPart;
    const float sink      = __bfloat162float(p.sink[qh]);
    float mt              = sink;
    for (int s = 0; s < p.splits; ++s) { mt = fmaxf(mt, part[s * kAttnPart]); }
    float zt = expf(sink - mt), acc[4] = {0, 0, 0, 0};
    for (int s = 0; s < p.splits; ++s) {
        const float ms = part[s * kAttnPart];
        const float c  = ms == -INFINITY ? 0.0F : expf(ms - mt);
        zt += part[s * kAttnPart + 1] * c;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (i + j < p.d) { acc[j] += part[s * kAttnPart + 2 + i + j] * c; }
        }
    }
    __nv_bfloat16* o = p.out + qh * p.d;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (i + j < p.d) { o[i + j] = __float2bfloat16(acc[j] / zt); }
    }
}

// These stripes coalesce the four channels even though the 130-float
// record stride alternates its 16-byte alignment. S is set by the host.
template <int S>
__global__ void attention_join_wide_kernel(AttnParams p, const __nv_bfloat16* gate) {
    // Replace the aligned gate kernel's trigger for a dependent output projection.
    if (gate && threadIdx.x == 0) pdl::trigger_dependents();
    const int h = blockIdx.x, col = p.first + blockIdx.y, lane = threadIdx.x, i = lane;
    const std::int64_t qh = static_cast<std::int64_t>(col) * p.q_heads + h;
    const float* part     = p.part + qh * p.splits * kAttnPart;
    const float sink      = __bfloat162float(p.sink[qh]);
    float mt              = sink;
#pragma unroll
    for (int s = 0; s < S; ++s) { mt = fmaxf(mt, part[s * kAttnPart]); }
    float zt = expf(sink - mt), acc[4] = {0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const float ms = part[s * kAttnPart];
        const float c  = ms == -INFINITY ? 0.0F : expf(ms - mt);
        zt             = __fmaf_rn(part[s * kAttnPart + 1], c, zt);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[j] = __fmaf_rn(part[s * kAttnPart + 2 + i + 32 * j], c, acc[j]);
        }
    }
    __nv_bfloat16* o = p.out + qh * p.d;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        // sigmoid_mul consumes the stored BF16 context.
        const auto y = __float2bfloat16(acc[j] / zt);
        o[i + 32 * j] =
            gate ? __float2bfloat16_rn(__bfloat162float(y) *
                                       sigmoid(__bfloat162float(gate[qh * p.d + i + 32 * j])))
                 : y;
    }
}

// One lane computes a split weight. Broadcast the two scalars, still
// visiting every split in order. A split has 130 floats including its
// two statistics, so every pair starts at the same alignment.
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

// The key splits a call takes: enough blocks to cover the SMs twice, at most kAttnMaxSplit.
// The current device's SMs, asked once a device (a host attribute query: graph-capture safe).
int device_sms() {
    constexpr int kDevices                  = 64;
    static std::atomic<int> cache[kDevices] = {};
    int device                              = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0) { return 1; }
    if (device < kDevices) {
        if (const int known = cache[device].load(std::memory_order_relaxed); known > 0) {
            return known;
        }
    }
    int count = 0;
    if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        count < 1) {
        return 1;
    }
    if (device < kDevices) { cache[device].store(count, std::memory_order_relaxed); }
    return count;
}

// The invariant profile takes the most at every width: a token's sum follows its splits.
int attention_splits(int groups, int columns) {
    if (invariant_routes_active()) { return kAttnMaxSplit; }
    const int sms    = device_sms();
    const int blocks = groups * columns;
    return std::clamp((2 * sms + blocks - 1) / blocks, 1, kAttnMaxSplit);
}

// The columns a launch of a call takes, whose partials the scratch holds at a time.
int attention_launch_columns(int columns) {
    return invariant_routes_active() ? std::min(columns, kAttnInvariantColumns) : columns;
}

// `columns` columns of a call from p.first on.
void launch_attention(const AttnParams& p, int columns, const __nv_bfloat16* gate,
                      cudaStream_t stream) {
    const dim3 grid(p.kv_heads, columns, p.splits);
    const auto launch = [&]<int G>() {
        if (p.d == 128) {
            attention_kernel<G, true><<<grid, 32 * kAttnWarps, 0, stream>>>(p);
        } else {
            attention_kernel<G><<<grid, 32 * kAttnWarps, 0, stream>>>(p);
        }
    };
    switch (p.q_heads / p.kv_heads) {
    case 1:
        launch.template operator()<1>();
        break;
    case 2:
        launch.template operator()<2>();
        break;
    case 3:
        if (p.splits == 1 && gate) {
            attention_kernel<3, true, true><<<grid, 32 * kAttnWarps, 0, stream>>>(p, gate);
        } else
            launch.template operator()<3>();
        break;
    default:
        launch.template operator()<4>();
        break;
    }
    CUDA_CHECK(cudaGetLastError());
    if (p.splits > 1) {
        if (p.d == 128) {
            // The caller may supply an FP32-aligned scratch view. Every later
            // split and head stays pair aligned if the first one is.
            const bool paired =
                gate && reinterpret_cast<std::uintptr_t>(p.part) % alignof(float2) == 0 &&
                reinterpret_cast<std::uintptr_t>(gate) % alignof(__nv_bfloat162) == 0 &&
                reinterpret_cast<std::uintptr_t>(p.out) % alignof(__nv_bfloat162) == 0;
            const auto launch = [&]<int S>() {
                if (paired)
                    attention_join_pairs_kernel<S>
                        <<<dim3(p.q_heads, columns), 32, 0, stream>>>(p, gate);
                else
                    attention_join_wide_kernel<S>
                        <<<dim3(p.q_heads, columns), 32, 0, stream>>>(p, gate);
            };
            static_assert(kAttnMaxSplit == 16);
            switch (p.splits) {
            case 2:
                launch.template operator()<2>();
                break;
            case 3:
                launch.template operator()<3>();
                break;
            case 4:
                launch.template operator()<4>();
                break;
            case 5:
                launch.template operator()<5>();
                break;
            case 6:
                launch.template operator()<6>();
                break;
            case 7:
                launch.template operator()<7>();
                break;
            case 8:
                launch.template operator()<8>();
                break;
            case 9:
                launch.template operator()<9>();
                break;
            case 10:
                launch.template operator()<10>();
                break;
            case 11:
                launch.template operator()<11>();
                break;
            case 12:
                launch.template operator()<12>();
                break;
            case 13:
                launch.template operator()<13>();
                break;
            case 14:
                launch.template operator()<14>();
                break;
            case 15:
                launch.template operator()<15>();
                break;
            case 16:
                launch.template operator()<16>();
                break;
            }
        } else {
            attention_join_kernel<<<dim3(p.q_heads, columns), 32, 0, stream>>>(p);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace

std::size_t inkling2_depth_mix_scratch_bytes(std::int32_t hidden, std::int32_t tokens) {
    const std::size_t chunks = (static_cast<std::size_t>(hidden) + kMixThreads - 1) / kMixThreads;
    return chunks * static_cast<std::size_t>(tokens) * kMixSums * sizeof(float);
}

namespace {
MixParams mix_params(const Inkling2MixStates& states, const Tensor& query, std::int32_t hidden,
                     std::int32_t tokens, const Inkling2MixOutputs& out, const char* op) {
    need(states.count >= 1 && states.count <= kInkling2MaxMixStates, op, "1..12 states");
    need(out.count >= 1 && out.count <= kInkling2MaxMixQueries, op, "1..4 outputs");
    need_f32(query, op, "query");
    need(query.ne[0] == hidden && query.ne[1] == out.count && hidden % 8 == 0 && tokens >= 1, op,
         "query must be [queries, H] with H % 8 == 0");
    MixParams p{};
    for (int s = 0; s < states.count; ++s) {
        need(states.data[static_cast<std::size_t>(s)] != nullptr, op, "null state");
        p.states[s] = static_cast<const __nv_bfloat16*>(states.data[static_cast<std::size_t>(s)]);
    }
    for (int r = 0; r < out.count; ++r) {
        need(out.data[static_cast<std::size_t>(r)] != nullptr, op, "null output");
        p.out[r] = static_cast<__nv_bfloat16*>(out.data[static_cast<std::size_t>(r)]);
    }
    p.query   = static_cast<const float*>(query.data);
    p.count   = states.count;
    p.queries = out.count;
    p.hidden  = hidden;
    return p;
}
} // namespace

bool try_inkling2_depth_pair(const Inkling2MixRequest& messages,
                             const Inkling2MixRequest& attention, std::int32_t hidden,
                             std::int32_t tokens, DeviceArena& work, cudaStream_t stream) {
    // At most nine chunks per token. Keep the token shortcut for wider grids.
    if (hidden < kMixThreads || hidden > 9 * kMixThreads || hidden % kMixThreads || tokens < 1 ||
        tokens > 16 || messages.states.count != 2 || messages.out.count != 4 ||
        attention.states.count < 2 || attention.states.count > 4 ||
        (attention.out.count != 1 && attention.out.count != 3) ||
        (attention.out.count == 1 && tokens >= 2 * device_sms())) {
        return false;
    }
    const auto request = [&](const Inkling2MixRequest& arg) {
        return mix_params(arg.states, arg.query, hidden, tokens, arg.out, "inkling2_depth_pair");
    };
    const auto msg = request(messages), attn = request(attention);
    auto scope      = work.scope();
    const int words = static_cast<int>(inkling2_depth_mix_scratch_bytes(hidden, tokens) / 4);
    auto* part      = static_cast<float*>(work.alloc(DType::FP32, {2 * words}).data);
    const dim3 grid(hidden / kMixThreads, tokens, 2);
    if (attn.queries == 1) {
        depth_pair_sums_kernel<1><<<grid, kMixThreads, 0, stream>>>(msg, attn, part, part + words);
    } else {
        depth_pair_sums_kernel<4><<<grid, kMixThreads, 0, stream>>>(msg, attn, part, part + words);
    }
    CUDA_CHECK(cudaGetLastError());
    depth_pair_out_kernel<<<grid, kMixThreads, 0, stream>>>(msg, attn, part, part + words);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void inkling2_depth_mix(const Inkling2MixStates& states, const Tensor& query, std::int32_t hidden,
                        std::int32_t tokens, const Inkling2MixOutputs& out, const Tensor& scratch,
                        cudaStream_t stream) {
    const char* op = "inkling2_depth_mix";
    const auto p   = mix_params(states, query, hidden, tokens, out, op);
    need(scratch.data != nullptr &&
             scratch.bytes() >= inkling2_depth_mix_scratch_bytes(hidden, tokens),
         op, "scratch of inkling2_depth_mix_scratch_bytes");
    const dim3 grid((hidden + kMixThreads - 1) / kMixThreads, tokens);
    float* part     = static_cast<float*>(scratch.data);
    constexpr int S = kInkling2MaxMixStates, Q = kInkling2MaxMixQueries;
    // Keep at least one full wave of 384-thread CTAs. Narrow rows
    // retain the chunk parallelism, including the paired output gather.
    if (hidden == 2304 && (p.queries == 3 || p.queries == 4) && p.count >= 2 && p.count <= 4 &&
        tokens >= 4 * device_sms()) {
        const auto kernel =
            p.count <= 2
                ? (p.queries == 3 ? depth_resident_kernel<2, 3> : depth_resident_kernel<2, 4>)
                : (p.queries == 3 ? depth_resident_kernel<4, 3> : depth_resident_kernel<4, 4>);
        kernel<<<tokens, 384, 0, stream>>>(p);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // A wide grid can replace cross-block partials with a shared score
    // table. Narrow batches still use the parallelism of multiple chunks.
    if (p.queries == 1 && p.count <= 8 && hidden >= 1024 && hidden <= 3072 &&
        hidden % kMixThreads == 0 && tokens >= 2 * device_sms()) {
        constexpr int block = 512;
        const int chunks    = hidden / kMixThreads;
        if (p.count <= S / 2) {
            depth_mix_token_kernel<S / 2, block><<<tokens, block, 0, stream>>>(p, chunks);
        } else {
            depth_mix_token_kernel<S, block><<<tokens, block, 0, stream>>>(p, chunks);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // Only the live state count changes. Scratch rows always hold all 60 totals.
    auto launch = [&]<int Live>() {
        if constexpr (Live <= 6) {
            if (p.queries == 1 && hidden == 9 * kMixThreads && tokens <= 16) {
                depth_short_sums<Live><<<grid, kMixThreads, 0, stream>>>(p, part);
                CUDA_CHECK(cudaGetLastError());
                depth_short_out<Live><<<grid, kMixThreads, 0, stream>>>(p, part);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        if (p.queries == 1) {
            depth_mix_sums_kernel<Live, 1><<<grid, kMixThreads, 0, stream>>>(p, part);
        } else {
            depth_mix_sums_kernel<Live, Q><<<grid, kMixThreads, 0, stream>>>(p, part);
        }
        CUDA_CHECK(cudaGetLastError());
        if constexpr (Live <= 4) {
            // Keep the narrow-row strategy below the token CTA threshold.
            if (p.queries > 1 && hidden == 9 * kMixThreads && tokens <= 2 * device_sms()) {
                depth_gather_kernel<Live><<<grid, kMixThreads, 0, stream>>>(p, part);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        depth_mix_out_kernel<Live><<<grid, kMixThreads, 0, stream>>>(p, part);
        CUDA_CHECK(cudaGetLastError());
    };
    if (p.count <= 2) {
        launch.operator()<2>();
    } else if (p.count <= 4) {
        launch.operator()<4>();
    } else if (p.count <= S / 2) {
        launch.operator()<S / 2>();
    } else {
        launch.operator()<S>();
    }
}

namespace {
void check_conv(const Tensor& x, const Tensor& weight, const Tensor& taps, int heads,
                const Inkling2ConvState& state, const Tensor& out, const Tensor* residual) {
    const char* op = "inkling2_conv";
    need_bf16(x, op, "x");
    need_bf16(out, op, "out");
    need_f32(weight, op, "weight");
    const int channels = x.ne[0], tokens = x.ne[1], batch = x.ne[2];
    need(state.data != nullptr && state.stride >= channels && state.rows >= 4 &&
             (state.rows & (state.rows - 1)) == 0 && state.positions != nullptr &&
             (batch == 1 || state.slots || state.slot_stride >= state.rows * state.stride),
         op, "a ring of a power of two of rows for every batch row, and the positions");
    need(state.stored == nullptr || tokens + 3 <= state.rows, op,
         "a ring that holds every column of a call that stores some of them");
    need(weight.ne[0] == 4 && weight.ne[1] == channels && out.ne[0] == channels &&
             out.ne[1] == tokens && out.ne[2] == batch && x.ne[3] == 1,
         op, "weight [C, 4], x and out [C, T, B]");
    const bool dynamic = taps.data != nullptr;
    if (dynamic) {
        need_bf16(taps, op, "taps");
        need(heads >= 1 && channels % heads == 0 && taps.ne[0] == heads * 4 &&
                 taps.ne[1] == tokens && taps.ne[2] == batch,
             op, "taps must be [heads * 4, T, B] with C % heads == 0");
    }
    if (residual) {
        need_bf16(*residual, op, "residual");
        need(!dynamic && residual->ne[0] == channels && residual->ne[1] == tokens &&
                 residual->ne[2] == batch && residual->ne[3] == 1,
             op, "static taps and residual [C,T,B]");
    }
}
} // namespace

void inkling2_conv(const Tensor& x, const Tensor& weight, const Tensor& taps, std::int32_t heads,
                   const Inkling2ConvState& state, Tensor& out, cudaStream_t stream,
                   const Tensor* residual) {
    check_conv(x, weight, taps, heads, state, out, residual);
    const int channels = x.ne[0], tokens = x.ne[1], batch = x.ne[2];
    const bool dynamic = taps.data != nullptr;
    const float scale  = 1.0F / std::sqrt(4.0F * (dynamic ? 2.0F : 1.0F) + 1.0F);
    const bool tiles_over_time =
        !dynamic && !residual && inkling2_conv_tiles(channels, tokens, batch) && !overlaps(x, out);
    const int threads  = tiles_over_time ? 128 : conv_threads(dynamic, tokens);
    const auto launch  = [&](auto kernel, int tiles = 1) {
        kernel<<<dim3((channels + threads - 1) / threads, batch, tiles), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const float*>(weight.data),
            dynamic ? static_cast<const __nv_bfloat16*>(taps.data) : nullptr, dynamic ? heads : 1,
            state, static_cast<__nv_bfloat16*>(out.data), channels, tokens, scale,
            residual ? static_cast<const __nv_bfloat16*>(residual->data) : nullptr);
    };
    if (tiles_over_time) {
        // Three overlapping source samples per strip. The first strip
        // alone owns a wrapping ring, as for the residual specialization.
        constexpr int tile = 16;
        launch(conv_kernel<tile, false, false, true>, (tokens + tile - 1) / tile);
    } else if (residual) {
        constexpr int tile = 4;
        if (tokens >= 8 && tokens <= tile * 65535 && !overlaps(x, out)) {
            launch(conv_kernel<tile, false, true, true>, (tokens + tile - 1) / tile);
        } else {
            launch_static_conv(tokens, [&]<int N>() { launch(conv_kernel<N, false, true>); });
        }
    } else if (dynamic) {
        launch(conv_kernel<1, true>);
    } else if (x.data == out.data && tokens >= 32 && channels % 32 == 0 &&
               std::int64_t(channels) * batch <= 128 * device_sms()) {
        conv_frame_kernel<<<dim3(channels / 32, batch), 256, 0, stream>>>(
            static_cast<__nv_bfloat16*>(out.data), static_cast<const float*>(weight.data), state,
            channels, tokens, scale);
    } else {
        launch_static_conv(tokens, [&]<int N>() { launch(conv_kernel<N, false>); });
    }
    CUDA_CHECK(cudaGetLastError());
}

void inkling2_moe_conv(const Tensor& x, const MoeWeights& weights, const MoeConfig& config,
                       Tensor& temporary, WorkspaceArena& workspace, const Tensor& weight,
                       const Inkling2ConvState& state, const Tensor& residual, Tensor& out,
                       cudaStream_t stream) {
    const int h = out.ne[0], t = out.ne[1], b = out.ne[2];
    Tensor rows = temporary.view({h, t, b});
    check_conv(rows, weight, {}, 1, state, out, &residual);
    need(x.ne[1] == t * b && temporary.ne[0] == h && temporary.ne[1] == t * b &&
             !overlaps(out, rows) && !overlaps(out, residual),
         "inkling2_moe_conv", "matching columns and disjoint output");
    const ExpertFilter filter{state,
                              static_cast<const float*>(weight.data),
                              static_cast<const __nv_bfloat16*>(residual.data),
                              static_cast<__nv_bfloat16*>(out.data),
                              1.0F / std::sqrt(5.0F),
                              t};
    detail::moe::CombineConsumer consumer{
        &filter, [](const detail::moe::CombineArgs& a, const void* context, cudaStream_t s) {
            const auto& p = *static_cast<const ExpertFilter*>(context);
            if (a.top_k != 8 || a.add_residual || a.shared || a.shared_gate || a.hidden % 64 ||
                p.tokens < 1 || p.tokens > 16 ||
                (p.tokens <= 8 && a.tokens >= detail::moe::kMoeBandEdgeTokens) ||
                reinterpret_cast<std::uintptr_t>(p.weight) % alignof(float4) != 0) {
                return false;
            }
            const dim3 grid(a.hidden / 64, a.tokens / p.tokens), block(32 * p.tokens);
            const auto kernel =
                p.tokens <= 8 ? expert_filter_kernel<false> : expert_filter_kernel<true>;
            if (a.pdl) {
                CUDA_CHECK(pdl::launch_dependent({grid, block, 0, s}, kernel, a, p));
            } else {
                kernel<<<grid, block, 0, s>>>(a, p);
                CUDA_CHECK(cudaGetLastError());
            }
            return true;
        }};
    detail::moe::moe_with_consumer(x, weights, config, MoeEpilogue::Store, temporary, workspace,
                                   stream, nullptr, &consumer);
    if (!consumer.used) inkling2_conv(rows, weight, {}, 1, state, out, stream, &residual);
}

void inkling2_conv_pair(Tensor& key, const Tensor& key_weight, const Tensor& key_taps,
                        const Inkling2ConvState& key_state, Tensor& value,
                        const Tensor& value_weight, const Tensor& value_taps,
                        const Inkling2ConvState& value_state, std::int32_t heads,
                        cudaStream_t stream) {
    const auto plane = [&](Tensor& x, const Tensor& w, const Tensor& taps,
                           const Inkling2ConvState& st) {
        check_conv(x, w, taps, heads, st, x, nullptr);
        return ConvPlane{static_cast<__nv_bfloat16*>(x.data), static_cast<const float*>(w.data),
                         static_cast<const __nv_bfloat16*>(taps.data), st};
    };
    const auto k       = plane(key, key_weight, key_taps, key_state);
    const auto v       = plane(value, value_weight, value_taps, value_state);
    const int channels = key.ne[0], tokens = key.ne[1], batch = key.ne[2];
    const bool dynamic = k.taps != nullptr;
    need(value.ne[0] == channels && value.ne[1] == tokens && value.ne[2] == batch &&
             dynamic == (v.taps != nullptr) && !overlaps(key, value) &&
             key_state.data != value_state.data && key_state.rows == value_state.rows,
         "inkling2_conv_pair", "equal shapes, matching tap modes and disjoint planes");
    const float scale = 1.f / std::sqrt(4.f * (dynamic ? 2.f : 1.f) + 1.f);
    // A temporal strip makes 16 token slices live at once. Stay on the
    // ordinary channel recurrence when that would overfill the grid.
    if (channels % 32 == 0 && tokens >= (dynamic ? 16 : 64) && tokens + 3 > key_state.rows &&
        std::int64_t(channels) * batch <= 64 * device_sms()) {
        constexpr int strip = 16;
        const dim3 strips(channels / 32, batch, 2);
        if (dynamic) {
            conv_strip_kernel<strip, true>
                <<<strips, strip * 32, 0, stream>>>(k, v, channels, tokens, heads, scale);
        } else {
            conv_strip_kernel<strip, false>
                <<<strips, strip * 32, 0, stream>>>(k, v, channels, tokens, heads, scale);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // At most one CTA per 32 channels of each plane, and limit
    // the total to 32 warps per SM across both planes.
    if (dynamic && tokens >= 4 && tokens <= 32 && channels % 32 == 0 &&
        std::int64_t(channels) * batch <= 512LL * device_sms() / tokens) {
        conv_parallel_kernel<<<dim3(channels / 32, batch, 2), 32 * tokens, 0, stream>>>(
            k, v, channels, tokens, heads, scale);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int threads = conv_threads(dynamic, tokens);
    const dim3 grid((channels + threads - 1) / threads, batch, 2);
    const auto launch = [&](auto kernel) {
        kernel<<<grid, threads, 0, stream>>>(k, v, channels, tokens, heads, scale);
    };
    if (dynamic)
        launch(conv_pair_kernel<1, true>);
    else
        launch_static_conv(tokens, [&]<int N>() { launch(conv_pair_kernel<N, false>); });
    CUDA_CHECK(cudaGetLastError());
}

namespace {
struct JointConvRow {
    Inkling2ConvState state;
    int first, columns;
};

struct JointConvArgs {
    JointConvRow row[8];
};

template <int Step, bool Dynamic>
__global__ void joint_kv_kernel(ConvPlane key, ConvPlane value, float scale,
                                const __grid_constant__ JointConvArgs rows) {
    const auto& row = rows.row[blockIdx.y];
    const auto p    = blockIdx.z ? value : key;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, c = blockIdx.x * 32 + lane;
    const int n = row.columns;
    const ConvRing ring(row.state, 0, n);
    const int h     = blockIdx.z * 1024 + c;
    const int first = row.first;
    const float w0 = p.weight[4 * c], w1 = p.weight[4 * c + 1], w2 = p.weight[4 * c + 2],
                w3 = p.weight[4 * c + 3];
    const int base = warp * Step;
    float x[Step + 3];
    // Load every local strip including the three-column halo. A
    // short prompt can have idle warps but all meet at the barrier.
#pragma unroll
    for (int i = 0; i < Step + 3; i++) {
        const int t = base + i - 3;
        x[i]        = t < 0 ? ring.read(t, h) : t < n ? bf(p.data, (first + t) * 1024 + c) : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Step; i++) {
        const int t = base + i;
        if (t >= n) break;
        const int col  = first + t;
        const float u0 = x[i], u1 = x[i + 1], u2 = x[i + 2], xt = x[i + 3];
        float y = xt + w0 * u0 + w1 * u1 + w2 * u2 + w3 * xt;
        if constexpr (Dynamic) {
            const int a = 4 * (col * 8 + c / 128);
            y += bf(p.taps, a) * xt + bf(p.taps, a + 1) * u2 + bf(p.taps, a + 2) * u1 +
                 bf(p.taps, a + 3) * u0;
        }
        p.data[col * 1024 + c] = __float2bfloat16(y * scale);
        if (ring.whole || t >= n - 3) ring.write(t, h, xt);
    }
}
} // namespace

bool try_inkling2_joint_kv(Tensor& key, const Tensor& key_weight, const Tensor& key_taps,
                           Tensor& value, const Tensor& value_weight, const Tensor& value_taps,
                           std::span<const Inkling2KvPrompt> prompts, cudaStream_t stream) {
    const bool dynamic = key_taps.data != nullptr;
    if (prompts.size() < 4 || prompts.size() > 8 || key.ne[0] != 1024 || value.ne[0] != 1024 ||
        key.ne[2] != 1 || value.ne[2] != 1 || key.ne[3] != 1 || value.ne[3] != 1 ||
        dynamic != (value_taps.data != nullptr) || overlaps(key, value))
        return false;
    JointConvArgs args{};
    int i = 0, total = 0, widest = 0;
    for (const auto& prompt : prompts) {
        const int n    = prompt.columns;
        const auto& st = prompt.state;
        if (n < 8 || n > 128 || st.stride < 2048 || !st.data || !st.positions || st.stored ||
            st.rows < 4 || (st.rows & (st.rows - 1)) != 0)
            return false;
        args.row[i++] = {st, total, n};
        total += n;
        widest = std::max(widest, n);
    }
    if (2 * total < i * widest || key.ne[1] != total || value.ne[1] != total) return false;
    const auto plane = [&](Tensor& x, const Tensor& w, const Tensor& taps, int offset) {
        check_conv(x, w, taps, 8, args.row[0].state.from(offset), x, nullptr);
        return ConvPlane{static_cast<__nv_bfloat16*>(x.data),
                         static_cast<const float*>(w.data),
                         static_cast<const __nv_bfloat16*>(taps.data),
                         {}};
    };
    const ConvPlane k = plane(key, key_weight, key_taps, 0),
                    v = plane(value, value_weight, value_taps, 1024);
    const float scale = 1.f / std::sqrt(dynamic ? 9.f : 5.f);
    const dim3 grid(32, i, 2);
    const auto launch = [&]<int Step>() {
        const int threads = ((widest + Step - 1) / Step) * 32;
        if (dynamic)
            joint_kv_kernel<Step, true><<<grid, threads, 0, stream>>>(k, v, scale, args);
        else
            joint_kv_kernel<Step, false><<<grid, threads, 0, stream>>>(k, v, scale, args);
    };
    if (widest <= 32)
        launch.template operator()<4>();
    else
        launch.template operator()<8>();
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void inkling2_control(const Tensor& cur, const Tensor& message, const Tensor& gain,
                      const Tensor& forget, Tensor& out, cudaStream_t stream) {
    const char* op = "inkling2_control";
    for (const Tensor* t : {&cur, &message, &gain, &forget, static_cast<const Tensor*>(&out)}) {
        need_bf16(*t, op, "every tensor");
        need(t->numel() == cur.numel(), op, "every tensor has cur's shape");
    }
    const std::int64_t n = cur.numel();
    // Keep at least 32 warps per SM when halving the thread count.
    const auto aligned = [](const Tensor& x) {
        return reinterpret_cast<std::uintptr_t>(x.data) % alignof(__nv_bfloat162) == 0;
    };
    if (n % 2 == 0 && n >= 8LL * 256 * device_class().sms && aligned(cur) && aligned(message) &&
        aligned(gain) && aligned(forget) && aligned(out)) {
        control_packet_kernel<<<static_cast<unsigned>((n + 255) / 256), 128, 0, stream>>>(
            static_cast<const __nv_bfloat162*>(cur.data),
            static_cast<const __nv_bfloat162*>(message.data),
            static_cast<const __nv_bfloat162*>(gain.data),
            static_cast<const __nv_bfloat162*>(forget.data), static_cast<__nv_bfloat162*>(out.data),
            n / 2);
    } else {
        control_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(cur.data),
            static_cast<const __nv_bfloat16*>(message.data),
            static_cast<const __nv_bfloat16*>(gain.data),
            static_cast<const __nv_bfloat16*>(forget.data), static_cast<__nv_bfloat16*>(out.data),
            n);
    }
    CUDA_CHECK(cudaGetLastError());
}

namespace {
struct CaptureGrid {
    Inkling2ConvState initial;
    __nv_bfloat16* ring[2];
    std::int64_t stride[2];
    int end[3];
    int tokens;
};

// The first tile both reads and commits the initial ring. Later
// tiles read only the source projection, even across a checkpoint.
// Each extra CTA owns one physical ring row for both later stops.
template <int Step>
__global__ void capture_conv_kernel(const __nv_bfloat16* x, const float* w,
                                    const __nv_bfloat16* skip, __nv_bfloat16* out, int channels,
                                    float scale, const __grid_constant__ CaptureGrid p) {
    const int tiles = (p.tokens + Step - 1) / Step;
    if (int(blockIdx.z) < tiles) {
        // The first piece and the full span both wrap. Only tile
        // zero can write history. Keep its tail at the first cut.
        const int stop = blockIdx.z ? p.tokens : p.end[0];
        apply_conv<Step, false, true, true>(x, w, nullptr, 1, p.initial, out, channels, stop, scale,
                                            skip);
        return;
    }
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int r = blockIdx.z - tiles, mask = p.initial.rows - 1, origin = p.initial.positions[0];
    const auto lag   = [&](int end) { return ((origin - r) + (end - 1)) & mask; };
    const auto input = [&](int t) {
        return __float2bfloat16(bf(x, std::int64_t(t) * channels + c));
    };
    // Rows changed concurrently by tile zero come from x. Do not
    // touch their ring cells, even when forwarding them unchanged.
    const int tail = lag(p.end[0]);
    __nv_bfloat16 value;
    if (tail < 3)
        value = input(p.end[0] - 1 - tail);
    else
        value = static_cast<const __nv_bfloat16*>(p.initial.data)[r * p.initial.stride + c];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (!p.ring[j]) break;
        const int end = p.end[j + 1], length = end - p.end[j];
        const int row = lag(end);
        if (row < (length + 3 <= p.initial.rows ? length : 3)) value = input(end - 1 - row);
        p.ring[j][r * p.stride[j] + c] = value;
    }
}

} // namespace

bool try_inkling2_capture_conv(const Tensor& x, const Tensor& weight, const Tensor& residual,
                               std::span<const Inkling2Capture> cuts, Tensor& out,
                               cudaStream_t stream) {
    constexpr int step = 8, threads = 128;
    const int tokens = x.ne[1], channels = x.ne[0];
    if (cuts.size() < 2 || cuts.size() > 3 || channels != 2304 || tokens < 1 || tokens > 2048 ||
        x.ne[2] != 1 || overlaps(x, out) || overlaps(residual, out))
        return false;
    CaptureGrid grid{};
    grid.tokens    = tokens;
    grid.initial   = cuts.front().state;
    const int rows = grid.initial.rows;
    if (rows > 32 || cuts.front().columns < rows || cuts.front().columns < step) return false;
    int seen = 0, i = 0;
    for (const auto& part : cuts) {
        const auto& st = part.state;
        if (st.slots || st.stored || st.rows != rows || part.columns <= 0 ||
            part.columns > tokens - seen)
            return false;
        check_conv(x, weight, {}, 1, st, out, &residual);
        seen += part.columns;
        grid.end[i] = seen;
        if (i > 0) {
            grid.ring[i - 1]   = static_cast<__nv_bfloat16*>(st.data);
            grid.stride[i - 1] = st.stride;
        }
        ++i;
    }
    if (seen != tokens) return false;
    const dim3 blocks((channels - 1) / threads + 1, 1, (tokens + step - 1) / step + rows);
    capture_conv_kernel<step><<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const float*>(weight.data),
        static_cast<const __nv_bfloat16*>(residual.data), static_cast<__nv_bfloat16*>(out.data),
        channels, 1.0F / std::sqrt(5.0F), grid);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void inkling2_norm_pair(const Tensor& a, const Tensor& b, Tensor& out, cudaStream_t stream) {
    const char* op = "inkling2_norm_pair";
    need_bf16(a, op, "a");
    need_bf16(b, op, "b");
    need_bf16(out, op, "out");
    need(a.ne[0] == b.ne[0] && a.ne[1] == b.ne[1] && out.ne[0] == 2 * a.ne[0] &&
             out.ne[1] == a.ne[1],
         op, "a, b [H, T] and out [2H, T]");
    if (a.ne[0] >= kNormThreads * 4 && a.ne[0] <= kNormThreads * 16) {
        const auto* x = static_cast<const __nv_bfloat16*>(a.data);
        const auto* y = static_cast<const __nv_bfloat16*>(b.data);
        auto* z       = static_cast<__nv_bfloat16*>(out.data);
        const dim3 grid(2, a.ne[1]);
        const auto address = reinterpret_cast<std::uintptr_t>(x) |
                             reinterpret_cast<std::uintptr_t>(y) |
                             reinterpret_cast<std::uintptr_t>(z);
        if (a.ne[0] == kNormThreads * kFullPairItems && a.ne[1] <= 8) {
            norm_pair_resident_kernel<kFullPairItems>
                <<<grid, kNormThreads, 0, stream>>>(x, y, z, a.ne[0]);
        } else if (a.ne[0] % 2 == 0 && address % alignof(__nv_bfloat162) == 0) {
            const auto launch = [&](auto kernel) {
                kernel<<<grid, kNormThreads / 2, 0, stream>>>(x, y, z, static_cast<int>(a.ne[0]));
            };
            if (a.ne[0] <= kNormThreads * 8)
                launch(norm_pair_packets_kernel<8>);
            else if (a.ne[0] <= kNormThreads * 10)
                launch(norm_pair_packets_kernel<10>);
            else if (a.ne[0] <= kNormThreads * 12)
                launch(norm_pair_packets_kernel<12>);
            else
                launch(norm_pair_packets_kernel<16>);
        } else if (a.ne[0] <= kNormThreads * 8) {
            norm_pair_resident_kernel<8><<<grid, kNormThreads, 0, stream>>>(x, y, z, a.ne[0]);
        } else {
            norm_pair_resident_kernel<16><<<grid, kNormThreads, 0, stream>>>(x, y, z, a.ne[0]);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    norm_pair_kernel<<<dim3(2, a.ne[1]), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a.data), static_cast<const __nv_bfloat16*>(b.data),
        static_cast<__nv_bfloat16*>(out.data), a.ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

bool try_inkling2_control_norm(std::span<const Inkling2ControlInput> inputs,
                               std::span<Tensor> outputs, float eps, cudaStream_t stream) {
    if ((inputs.size() != 1 && inputs.size() != 3) || outputs.size() != inputs.size() ||
        !std::isfinite(eps) || eps <= 0)
        return false;
    const int d = inputs[0].current.ne[0], t = inputs[0].current.ne[1];
    if (d < 1024 || d > 4096 || d % 2 != 0 || t < 1) return false;
    if (inputs.size() == 1 && (d > 3072 || t < 2 * device_class().sms)) return false;
    auto fits = [&](const Tensor& x, int rows) {
        return x.dtype == DType::BF16 && x.ne[0] == d && x.ne[1] == rows && x.ne[2] == 1 &&
               x.ne[3] == 1 && x.data != nullptr && x.is_contiguous() &&
               reinterpret_cast<std::uintptr_t>(x.data) % 4 == 0;
    };
    for (const auto& x : inputs) {
        if (!fits(x.current, t) || !fits(x.message, t) || !fits(x.gain, t) || !fits(x.forget, t) ||
            !fits(x.weight, 1))
            return false;
    }
    ControllerNorm p[3]{};
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto& out = outputs[i];
        if (!fits(out, t)) return false;
        for (std::size_t j = 0; j < i; ++j)
            if (overlaps(out, outputs[j])) return false;
        for (const auto& x : inputs)
            for (const auto* src : {&x.current, &x.message, &x.gain, &x.forget, &x.weight})
                if (overlaps(out, *src)) return false;
        const auto& x    = inputs[i];
        const auto pairs = [](const Tensor& v) {
            return static_cast<const __nv_bfloat162*>(v.data);
        };
        p[i] = {pairs(x.current), pairs(x.message), pairs(x.gain),
                pairs(x.forget),  pairs(x.weight),  static_cast<__nv_bfloat162*>(out.data)};
    }
    // Match the exact ordinary RMSNorm reduction, including its 2048-wide topology.
    const auto kernel = d == 2048   ? controller_norm_kernel<512, 2, true>
                        : d <= 3072 ? controller_norm_kernel<256, 6, false>
                                    : controller_norm_kernel<512, 8, false>;
    const dim3 grid(t, static_cast<unsigned>(inputs.size()));
    const int block = d == 2048 || d > 3072 ? 512 : 256;
    kernel<<<grid, block, 0, stream>>>(p[0], p[1], p[2], d, eps);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void inkling2_message_pairs(const Tensor (&cur)[3], const Tensor (&msg)[4], Tensor (&out)[3],
                            cudaStream_t stream) {
    const int h = cur[0].ne[0], t = cur[0].ne[1];
    // Beyond L2 the old grids can reuse the common source more effectively.
    // Charge all six inputs even if three are views of one source.
    if (h < 1024 || h > 4096 || t < 1 ||
        static_cast<std::size_t>(h) * t * 12 * sizeof(__nv_bfloat16) >
            class_l2_bytes(device_class())) {
        for (int i = 0; i < 3; ++i) inkling2_norm_pair(cur[i], msg[i], out[i], stream);
        return;
    }
    ControllerPairs p{};
    constexpr const char* op = "inkling2_message_pairs";
    for (int i = 0; i < 3; ++i) {
        need_bf16(cur[i], op, "current");
        need_bf16(msg[i], op, "message");
        need_bf16(out[i], op, "pair");
        need(cur[i].ne[0] == h && msg[i].ne[0] == h && out[i].ne[0] == 2 * h && cur[i].ne[1] == t &&
                 msg[i].ne[1] == t && out[i].ne[1] == t,
             op, "[H,T] halves and [2H,T] outputs");
        p.cur[i] = static_cast<const __nv_bfloat16*>(cur[i].data);
        p.msg[i] = static_cast<const __nv_bfloat16*>(msg[i].data);
        p.out[i] = static_cast<__nv_bfloat16*>(out[i].data);
    }
    const bool common = p.cur[0] == p.cur[1] && p.cur[0] == p.cur[2];
    auto kernel =
        h <= 2048
            ? (common ? controller_pairs_kernel<8, true> : controller_pairs_kernel<8, false>)
            : (common ? controller_pairs_kernel<16, true> : controller_pairs_kernel<16, false>);
    // The full nine-stripe form also avoids the partially populated
    // sixteen-stripe pass on a prompt that fits the L2 guard above.
    if (h == kNormThreads * kFullPairItems) {
        kernel = common ? controller_pairs_kernel<kFullPairItems, true>
                        : controller_pairs_kernel<kFullPairItems, false>;
    }
    kernel<<<dim3(t, common ? 4 : 6), 256, 0, stream>>>(p, h);
    CUDA_CHECK(cudaGetLastError());
}

namespace {
StripeParams prepare_args(Tensor& q, const Tensor& k, const Tensor& v, Tensor& r,
                          const Tensor& q_clip, const Tensor& rel_clip, const Tensor& positions,
                          const Inkling2PrepareParams& params) {
    const char* op = "inkling2_attention_prepare";
    need_bf16(q, op, "q");
    need_bf16(k, op, "k");
    need_bf16(v, op, "v");
    need_bf16(r, op, "r");
    need_f32(q_clip, op, "q_clip");
    need_f32(rel_clip, op, "rel_clip");
    const int d = q.ne[0], hq = q.ne[1], hkv = k.ne[1], dr = r.ne[0], tokens = q.ne[2];
    need(d <= 256 && dr <= 256 && k.ne[0] == d && v.ne[0] == d && v.ne[1] == hkv && r.ne[1] == hq &&
             k.ne[2] == tokens && v.ne[2] == tokens && r.ne[2] == tokens && q_clip.ne[0] == d &&
             q_clip.ne[1] == hq && rel_clip.ne[0] == dr && rel_clip.ne[1] == hq &&
             positions.ne[0] == tokens,
         op, "shapes q [D, Hq, T], k/v [D, Hkv, T], r [Dr, Hq, T], clips [Hq, D] / [Hq, Dr]");
    StripeParams p{};
    p.q = static_cast<__nv_bfloat16*>(q.data), p.k = static_cast<__nv_bfloat16*>(k.data);
    p.v = static_cast<__nv_bfloat16*>(v.data), p.r = static_cast<__nv_bfloat16*>(r.data);
    p.q_clip    = static_cast<const float*>(q_clip.data),
    p.rel_clip  = static_cast<const float*>(rel_clip.data);
    p.positions = static_cast<const std::int32_t*>(positions.data);
    p.q_heads = hq, p.kv_heads = hkv, p.d = d, p.dr = dr;
    p.qk_clip = params.qk_clip, p.rel_clip_value = params.rel_clip, p.eps = params.eps;
    p.alpha = params.alpha, p.floor = params.floor, p.full = params.full;
    if (params.append) {
        const auto& cache  = *params.append;
        const auto binding = detail::gemma4_kv_binding(cache, d, hkv, op);
        const int t        = params.row_tokens;
        need(d == 128 && dr == 16 && !binding.fp8 && cache.window >= 0 && t >= 1 &&
                 t <= binding.address.capacity && std::int64_t(t) * binding.batch == tokens &&
                 positions.data && positions.dtype == DType::I32 && positions.is_contiguous() &&
                 positions.ne[1] == 1 && positions.ne[2] == 1 && positions.ne[3] == 1,
             op, "BF16 append needs D128/Dr16, one cache binding per sequence and I32 positions");
        p.cache = {static_cast<__nv_bfloat16*>(cache.k.data),
                   static_cast<__nv_bfloat16*>(cache.v.data), binding.address, t};
    }
    return p;
}
} // namespace

// One complete prompt piece. As in inkling2_prepare_to_cache, K and V
// remain immutable. Filter their projections into the cache and advance
// both convolution rings. Use the same weights and taps as inkling2_conv_pair.
void inkling2_filter_to_cache(Tensor& q, const Tensor& k, const Tensor& v, Tensor& r,
                              const Tensor& q_clip, const Tensor& rel_clip, const Tensor& positions,
                              const Inkling2PrepareParams& params, const Tensor& key_weight,
                              const Tensor& value_weight, const Tensor& key_taps,
                              const Tensor& value_taps, const Inkling2ConvState& key_state,
                              const Inkling2ConvState& value_state, cudaStream_t stream) {
    constexpr auto op = "inkling2_filter_to_cache";
    need(params.append, op, "missing cache");
    const auto p     = prepare_args(q, k, v, r, q_clip, rel_clip, positions, params);
    const int tokens = p.cache.tokens, batch = q.ne[2] / tokens;
    constexpr int step = 4;
    need(tokens >= step && tokens <= step * 65535 && q.ne[2] <= 65535 && p.q_heads % 4 == 0 &&
             p.kv_heads >= 2 && p.kv_heads <= 16,
         op, "a complete prompt with four query rows per block");
    const auto plane = [&](const Tensor& x, const Tensor& w, const Tensor& taps,
                           const Inkling2ConvState& st) {
        const auto rows = x.view({128 * p.kv_heads, tokens, batch});
        check_conv(rows, w, taps, p.kv_heads, st, rows, nullptr);
        return ConvPlane{static_cast<__nv_bfloat16*>(x.data), static_cast<const float*>(w.data),
                         static_cast<const __nv_bfloat16*>(taps.data), st};
    };
    const auto key   = plane(k, key_weight, key_taps, key_state);
    const auto value = plane(v, value_weight, value_taps, value_state);
    need((key.taps != nullptr) == p.full && (value.taps != nullptr) == p.full &&
             key_state.rows == value_state.rows && key_state.data != value_state.data &&
             !overlaps(k, v) && !overlaps(q, k) && !overlaps(q, v) && !overlaps(r, k) &&
             !overlaps(r, v) && !overlaps(q, r),
         op, "matched tap modes and disjoint planes");
    const auto fn     = p.full ? filter_cache_kernel<step, true> : filter_cache_kernel<step, false>;
    const float scale = 1.f / std::sqrt(p.full ? 9.f : 5.f);
    fn<<<dim3(2 * p.kv_heads, batch, (tokens + step - 1) / step), 128, 0, stream>>>(p, key, value,
                                                                                    scale);
    CUDA_CHECK(cudaGetLastError());
    // Complete query groups stop exactly at the first key stripe.
    prepare_to_cache_kernel<<<dim3(p.q_heads / 4, q.ne[2]), 128, 0, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

bool try_inkling2_conv_prepare(Tensor& q, Tensor& k, Tensor& v, Tensor& r, const Tensor& q_clip,
                               const Tensor& rel_clip, const Tensor& positions,
                               const Inkling2PrepareParams& params, std::int32_t tokens,
                               const Tensor& key_weight, const Tensor& value_weight,
                               const Inkling2ConvState& key_state,
                               const Inkling2ConvState& value_state, cudaStream_t stream) {
    if (params.full || tokens < 1 || tokens >= 8 ||
        (params.append && params.row_tokens != tokens) || q.ne[0] != 128 || r.ne[0] != 16 ||
        q.ne[2] % tokens || q.ne[2] / tokens > 65535 || k.ne[1] > INT32_MAX / 128 ||
        q.ne[1] > INT32_MAX / 128)
        return false;
    const auto p    = prepare_args(q, k, v, r, q_clip, rel_clip, positions, params);
    const int batch = q.ne[2] / tokens, channels = p.kv_heads * 128;
    const auto kr = k.view({channels, tokens, batch}), vr = v.view({channels, tokens, batch});
    check_conv(kr, key_weight, {}, 1, key_state, kr, nullptr);
    check_conv(vr, value_weight, {}, 1, value_state, vr, nullptr);
    if (key_state.data == value_state.data || key_state.rows != value_state.rows ||
        overlaps(k, v) || overlaps(q, k) || overlaps(q, v) || overlaps(q, r) || overlaps(r, k) ||
        overlaps(r, v))
        return false;
    const ConvPlane key{p.k, static_cast<const float*>(key_weight.data), nullptr, key_state};
    const ConvPlane value{p.v, static_cast<const float*>(value_weight.data), nullptr, value_state};
    const int stripes = (2 * p.q_heads + 3) / 4;
    if (std::int64_t(2 * p.kv_heads + tokens * stripes) * batch > INT32_MAX) return false;
    const dim3 grid(2 * p.kv_heads + tokens * stripes, batch);
    const auto kernel = tokens == 1   ? conv_prepare_kernel<1>
                        : tokens <= 4 ? conv_prepare_kernel<4>
                                      : conv_prepare_kernel<7>;
    kernel<<<grid, 128, 0, stream>>>(p, key, value, tokens, 1.f / std::sqrt(5.f));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void inkling2_attention_prepare(Tensor& q, Tensor& k, Tensor& v, Tensor& r, const Tensor& q_clip,
                                const Tensor& rel_clip, const Tensor& positions,
                                const Inkling2PrepareParams& params, cudaStream_t stream) {
    const auto p = prepare_args(q, k, v, r, q_clip, rel_clip, positions, params);
    const int d = p.d, dr = p.dr, hq = p.q_heads, hkv = p.kv_heads, tokens = q.ne[2];
    if (d == 128 && dr == 16) {
        const dim3 grid((2 * (hq + hkv) + 3) / 4, tokens);
        if (p.cache.key) {
            prepare_append_kernel<<<grid, 128, 0, stream>>>(p);
        } else {
            prepare_stripes_kernel<<<grid, 128, 0, stream>>>(p);
        }
    } else {
        prepare_kernel<<<dim3(2 * hq + 2 * hkv, tokens), 32, 0, stream>>>(p);
    }
    CUDA_CHECK(cudaGetLastError());
}

void inkling2_prepare_to_cache(Tensor& q, const Tensor& k, const Tensor& v, Tensor& r,
                               const Tensor& q_clip, const Tensor& rel_clip,
                               const Tensor& positions, const Inkling2PrepareParams& params,
                               cudaStream_t stream) {
    need(params.append, "inkling2_prepare_to_cache", "missing cache");
    const auto p = prepare_args(q, k, v, r, q_clip, rel_clip, positions, params);
    const dim3 grid((p.q_heads + 2 * p.kv_heads + 3) / 4, q.ne[2]);
    // Keep at least 32 query warps per SM after packing.
    if (!(p.q_heads % 2) && std::int64_t(p.q_heads) * q.ne[2] >= 64LL * device_class().sms &&
        reinterpret_cast<std::uintptr_t>(p.q) % alignof(__nv_bfloat162) == 0 &&
        reinterpret_cast<std::uintptr_t>(p.q_clip) % alignof(float2) == 0) {
        const dim3 packed((p.q_heads / 2 + 2 * p.kv_heads + 3) / 4, q.ne[2]);
        prepare_two_queries_kernel<<<packed, 128, 0, stream>>>(p);
    } else {
        prepare_to_cache_kernel<<<grid, 128, 0, stream>>>(p);
    }
    CUDA_CHECK(cudaGetLastError());
}

std::size_t inkling2_attention_scratch_bytes(std::int32_t q_heads, std::int32_t kv_heads,
                                             std::int32_t columns) {
    const int splits = attention_splits(kv_heads, columns);
    if (splits == 1) { return 0; }
    return static_cast<std::size_t>(attention_launch_columns(columns)) * q_heads * splits *
           kAttnPart * sizeof(float);
}

void inkling2_attention(const Tensor& q, const Tensor& r, const Tensor& sink, const Tensor& bias,
                        const Gemma4KvLayer& cache, const Tensor& positions, std::int32_t extent,
                        const Tensor& scratch, Tensor& out, cudaStream_t stream,
                        const Tensor& gate) {
    const char* op = "inkling2_attention";
    need_bf16(q, op, "q");
    need_bf16(r, op, "r");
    need_bf16(sink, op, "sink");
    need_bf16(out, op, "out");
    need_f32(bias, op, "bias");
    const int d = q.ne[0], hq = q.ne[1], tokens = q.ne[2], batch = q.ne[3], dr = r.ne[0];
    const auto kv =
        detail::gemma4_kv_binding(cache, d, cache.k.ne[cache.block_tables.data ? 3 : 2], op);
    const int hkv = cache.k.ne[cache.block_tables.data ? 3 : 2];
    need(!kv.fp8, op, "BF16 cache planes");
    need(kv.batch == batch, op, "one binding a batch row");
    need(d <= 128 && d % 4 == 0 && dr <= 32 && hq % hkv == 0 && hq / hkv <= kAttnMaxGroup &&
             r.ne[1] == hq && r.ne[2] == tokens && r.ne[3] == batch && sink.ne[0] == hq &&
             sink.ne[1] == tokens && sink.ne[2] == batch && bias.ne[0] == dr &&
             bias.ne[1] == extent && positions.ne[0] == tokens && positions.ne[1] == batch &&
             out.ne[0] == d && out.ne[1] == hq && out.ne[2] == tokens && out.ne[3] == batch,
         op,
         "D <= 128 (a multiple of 4), Dr <= 32, Hq / Hkv <= 4, q/out [D, Hq, T, B], "
         "r [Dr, Hq, T, B], sink [Hq, T, B], "
         "bias [extent, Dr], positions [T, B]");
    if (gate.data) {
        need_bf16(gate, op, "gate");
        need(gate.ne[0] == d && gate.ne[1] == hq && gate.ne[2] == tokens && gate.ne[3] == batch &&
                 !overlaps(gate, out),
             op, "separate gate [D, Hq, T, B]");
    }
    if (detail::inkling2_prompt_takes(d, dr, tokens)) {
        detail::inkling2_prompt_attention(
            {.q         = static_cast<const __nv_bfloat16*>(q.data),
             .r         = static_cast<const __nv_bfloat16*>(r.data),
             .sink      = static_cast<const __nv_bfloat16*>(sink.data),
             .k         = static_cast<const __nv_bfloat16*>(cache.k.data),
             .v         = static_cast<const __nv_bfloat16*>(cache.v.data),
             .bias      = static_cast<const float*>(bias.data),
             .positions = static_cast<const std::int32_t*>(positions.data),
             .out       = static_cast<__nv_bfloat16*>(out.data),
             .kv        = kv.address,
             .q_heads   = hq,
             .kv_heads  = hkv,
             .extent    = extent,
             .window    = cache.window,
             .tokens    = tokens},
            batch, stream);
        if (gate.data) sigmoid_mul(gate, out, stream);
        return;
    }
    AttnParams p{};
    p.q         = static_cast<const __nv_bfloat16*>(q.data),
    p.r         = static_cast<const __nv_bfloat16*>(r.data);
    p.sink      = static_cast<const __nv_bfloat16*>(sink.data);
    p.k         = static_cast<const __nv_bfloat16*>(cache.k.data),
    p.v         = static_cast<const __nv_bfloat16*>(cache.v.data);
    p.bias      = static_cast<const float*>(bias.data),
    p.positions = static_cast<const std::int32_t*>(positions.data);
    p.out       = static_cast<__nv_bfloat16*>(out.data);
    p.kv        = kv.address;
    p.q_heads = hq, p.kv_heads = hkv, p.d = d, p.dr = dr, p.tokens = tokens;
    p.extent = extent, p.window = cache.window;
    const int columns = tokens * batch;
    p.splits          = attention_splits(hkv, columns);
    if (p.splits > 1) {
        need(scratch.data != nullptr &&
                 scratch.bytes() >= inkling2_attention_scratch_bytes(hq, hkv, columns),
             op, "scratch of inkling2_attention_scratch_bytes");
        need(!gate.data || !overlaps(gate, scratch), op, "gate outside the partials");
        p.part = static_cast<float*>(scratch.data);
    }
    const auto* fuse = d == 128 && (p.splits > 1 || hq / hkv == 3)
                           ? static_cast<const __nv_bfloat16*>(gate.data)
                           : nullptr;
    const int most = attention_launch_columns(columns);
    for (; p.first < columns; p.first += most) {
        launch_attention(p, std::min(most, columns - p.first), fuse, stream);
        // The next launch's partials take this one's place.
        if (p.splits > 1) { p.part -= std::ptrdiff_t(most) * hq * p.splits * kAttnPart; }
    }
    if (gate.data && !fuse) sigmoid_mul(gate, out, stream);
}

} // namespace ninferno::ops
