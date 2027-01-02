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

namespace base {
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
}
namespace u1h {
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
}
struct Input{
 int H,T,C,Q,D;
 Buf<B> input,out;
 Buf<float> query,part;
 MixParams p{};
 std::vector<B> x;
 std::vector<float> q;
 Input(int h,int t,int count,int queries):H(h),T(t),C(count),Q(queries),D(h*t),
    input(C*D),out(Q*D),query(Q*H),part(((H+255)/256)*T*60),x(input.n),q(vals<float>(query.n,.5f)){
    auto block=vals<B>(4093,.75f);
    for(size_t i=0;i<x.size();++i)x[i]=block[i%block.size()];
    input.up(x);query.up(q);
    p.hidden=H;p.queries=Q;p.count=C;p.query=query.p;
    for(int i=0;i<C;++i)p.states[i]=input.p+i*D;
    for(int i=0;i<Q;++i)p.out[i]=out.p+i*D;
 }
 void validate(const std::vector<B>& gold)const{
   for(int t=0;t<T;++t){
    if(t>2&&t+1<T&&t!=T/2&&t!=T/3)continue;
    double factor[12],score[12];
    for(int j=0;j<Q;++j){
     double top=-1e30,total=0;
     for(int i=0;i<C;++i){
      double dot=0,sq=0;
      for(int h=0;h<H;++h){
       double v=float(x[i*D+t*H+h]);
       dot+=v*q[j*H+h];sq+=v*v;
      }
      factor[i]=1./std::sqrt(sq/H+1e-6);
      score[i]=dot*factor[i]/std::sqrt(double(H));top=std::max(top,score[i]);
     }
     for(int i=0;i<C;++i)total+=std::exp(score[i]-top);
     for(int i=0;i<C;++i)factor[i]*=std::exp(score[i]-top)/total;
     for(int h=0;h<H;++h){
      double v=0;
      for(int i=0;i<C;++i)v+=double(float(x[i*D+t*H+h]))*factor[i];
      VALID(std::abs(v-float(gold[j*D+t*H+h])) <= .00005+.005*std::abs(v));
     }
    }
   }
 }
};
void trial(int mode,int h,int t,int count,int q){
 Input x(h,t,count,q);
 int n=h/256;
 dim3 grid(n,t);
 if(mode==1){
   if(count<=2)base::depth_mix_sums_kernel<2,4><<<grid,256,0,s>>>(x.p,x.part.p);
   else base::depth_mix_sums_kernel<4,4><<<grid,256,0,s>>>(x.p,x.part.p);
 }
 const bool target=n==9&&t<=2*sms;
 auto launch=[&](bool cand){
   cand=cand&&target;
   if(mode==1){
    if(count<=2){
     auto fn=cand?u1h::depth_gather_kernel<2>:base::depth_mix_out_kernel<2>;
     fn<<<grid,256,0,s>>>(x.p,x.part.p);
    }else{
     auto fn=cand?u1h::depth_gather_kernel<4>:base::depth_mix_out_kernel<4>;
     fn<<<grid,256,0,s>>>(x.p,x.part.p);
    }
   }else{
   }
 };
 std::vector<B> gold;
 check(launch,[&](bool cand){
   auto y=x.out.get();
   if(cand)compare(y,gold);
   else{gold=y;x.validate(gold);x.out.reset();}
 });
 bench("u1h",h,t,count,q,int(target),t>=256?8:40,launch);
}

void run(){
 for(int h:{2048,2304,2560})for(int t:{2,6,11,13,16,19,35,sms-1,sms+1,2*sms-1,2*sms+2,277})
 for(int k:{1,2,3,4})for(int q:{2,3,4}){
  if((h!=2304||t>2*sms)&&(q!=4||k!=3))continue;
  trial(1,h,t,k,q);
 }
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");ink::run();CK(cudaStreamDestroy(s));return 0;}
