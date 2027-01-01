// The Mamba2 scan of a prompt, a chunk of 32 tokens at a time on the BF16 MMA (decision 443).
//
// Token by token (mamba2.cu) every entry of the state reads its B and its C from shared memory
// for two products, and the loads, not the products, are the time. Unrolled over a chunk the
// recurrence is matrix products. With dt_i a token's step, S_i the sum of the chunk's steps up to
// it, D(s) = exp(A s), H the state [P,N] before the chunk, x [P,J], B and C [N,J]:
//
//   y_j = D(S_j) H C_j + sum_{i <= j} x_i dt_i D(S_j - S_i) (B_i . C_j) + d x_j
//   H'  = D(S_J) H     + sum_i       x_i dt_i D(S_J - S_i) B_i
//
// x, B and C are BF16 and enter as they are. H and the two scaled factors are FP32 and enter as
// two BF16 terms, the value and what it leaves: 16 significant bits. The sums are FP32.
//
// One CTA per (head, 32 of its 64 channels, row). A lane keeps its entries of H in the
// accumulators of the product that makes them.

#include "ops/mamba2/chunked.h"

#include "core/device.h"
#include "core/device_class.h"
#include "core/pdl.cuh"
#include "ninferno/ops/prefill_routes.h"
#include "ops/common/mma.cuh"

#include <cuda_fp16.h>

namespace ninferno::ops::detail {
namespace {

constexpr int kState   = 128;
constexpr int kHeadDim = 64;
constexpr int kRows    = 32; // channels of a CTA
constexpr int kChunk   = 32; // tokens
constexpr int kThreads = 256;

using Bf = __nv_bfloat16;

// What a CTA shares. Rows of eight consecutive indices lie in distinct 16-byte banks.
struct Shared {
    struct {
        Bf high[kRows * kState], low[kRows * kState]; // H [p][n]
    } state;

    struct {
        Bf mix_high[kChunk * kChunk], mix_low[kChunk * kChunk]; // [i][j]: x_i's share of y_j
        Bf in_high[kRows * kChunk], in_low[kRows * kChunk];     // [p][i]: x_i's share of H'
    } scaled;

    Bf b[kChunk * kState];   // [i][n]
    Bf c[kChunk * kState];   // [j][n]
    Bf x[kRows * kChunk];    // [p][i]
    float step[kChunk], time[kChunk], factor[kChunk];
};

struct Wide {
    __device__ __forceinline__ int operator()(int row, int k) const {
        return row * kState + (k ^ ((row & 7) * 8));
    }
};

struct Narrow {
    __device__ __forceinline__ int operator()(int row, int k) const {
        return row * kChunk + (k ^ (((row >> 1) & 3) * 8));
    }
};

__device__ __forceinline__ float value(Bf v) { return __bfloat162float(v); }

// v as the sum of two BF16 values.
struct Split {
    Bf high, low;
};

__device__ __forceinline__ Split split(float v) {
    const Bf high = __float2bfloat16_rn(v);
    return {high, __float2bfloat16_rn(v - value(high))};
}

__device__ __forceinline__ unsigned pack(Bf a, Bf b) {
    return static_cast<unsigned>(__bfloat16_as_ushort(a)) |
           (static_cast<unsigned>(__bfloat16_as_ushort(b)) << 16);
}

// The A operand of an m16n8k16 product: 16 rows from `row` on, 16 of K from `k`.
template <class Index>
__device__ __forceinline__ void load_a(const Bf* p, Index index, int row, int k, int lane,
                                       unsigned (&a)[4]) {
    const int part = lane >> 3;
    ldmatrix_x4(a[0], a[1], a[2], a[3],
                smem_addr(p + index(row + (lane & 7) + (part & 1) * 8, k + (part >> 1) * 8)));
}

template <class Index>
__device__ __forceinline__ void load_b(const Bf* p, Index index, int column, int k, int lane,
                                       unsigned (&b)[2]) {
    ldmatrix_x2(b[0], b[1], smem_addr(p + index(column + (lane & 7), k + ((lane >> 3) & 1) * 8)));
}

__device__ __forceinline__ void multiply(float (&c)[4], const unsigned (&a)[4],
                                         const unsigned (&b)[2]) {
    mma_bf16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b[0], b[1]);
}

__device__ __forceinline__ float load_state(const float* p) { return *p; }

__device__ __forceinline__ float load_state(const Bf* p) { return value(*p); }

__device__ __forceinline__ float load_state(const __half* p) { return __half2float(*p); }

__device__ __forceinline__ void store_state(float* p, float v) { *p = v; }

__device__ __forceinline__ void store_state(Bf* p, float v) { *p = __float2bfloat16_rn(v); }

// FP16 saturates at its largest finite value; NaN stays NaN (mamba2.cu).
__device__ __forceinline__ void store_state(__half* p, float v) {
    *p = __float2half_rn(v != v ? v : fminf(fmaxf(v, -65504.0F), 65504.0F));
}

// Two CTAs an SM, in 128 registers a thread: each has one product under way at a time, and the
// other runs in its pauses (4,096 tokens on an RTX 5070 Ti: 523 us for 665).
template <class StateT>
__global__ __launch_bounds__(kThreads, 2) void chunked_scan_kernel(ChunkedScanArgs a) {
    // The gated norm behind this grid may launch now: it waits before it reads y.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    extern __shared__ __align__(128) unsigned char chunked_shared[];
    auto& s = *reinterpret_cast<Shared*>(chunked_shared);
    constexpr Wide wide;
    constexpr Narrow narrow;

    const int h = static_cast<int>(blockIdx.x), half = static_cast<int>(blockIdx.y) * kRows;
    const int t = static_cast<int>(threadIdx.x), warp = t >> 5, lane = t & 31;
    const int inner  = a.heads * kHeadDim;
    const int group  = h / (a.heads / a.groups);
    const auto first = static_cast<std::int64_t>(blockIdx.z) * a.row_tokens;
    const float A = -__expf(a.a_log[h]), d = a.d[h], bias = a.dt_bias[h];

    // The lane's place in a product of 16 rows by 8 columns: rows g and g + 8, two columns.
    const int g = lane >> 2, two = (lane & 3) * 2;
    const int row = (warp & 1) * 16, column = (warp >> 1) * 8;
    // Its entries of H: four products side by side.
    constexpr int kTiles = 4;
    const int entry      = (warp >> 1) * 8 * kTiles;
    auto* const states =
        static_cast<StateT*>(a.states) +
        ((static_cast<std::int64_t>(a.slots[blockIdx.z]) * a.heads + h) * kHeadDim + half + row +
         g) *
            kState +
        entry + two;
    float state[kTiles][4];
#pragma unroll
    for (int i = 0; i < kTiles; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            state[i][e] = load_state(states + i * 8 + (e >> 1) * 8 * kState + (e & 1));

    // A chunk's operands, held in registers while the one before it runs.
    constexpr int kStaged  = kChunk * kState / 2 / kThreads,
                  kStagedX = kChunk * kRows / 2 / kThreads;
    unsigned next_b[kStaged], next_c[kStaged], next_x[kStagedX];
    float next_dt    = 0.0F;
    const auto fetch = [&](int start) {
        const int count     = min(kChunk, a.row_tokens - start);
        const auto* columns = a.xbc + (first + start) * a.ldxbc;
#pragma unroll
        for (int u = 0; u < kStaged; ++u) {
            const int token = u * (kThreads / 64) + (t >> 6);
            next_b[u] = next_c[u] = 0U;
            if (token < count) {
                const auto* p = columns + token * a.ldxbc + inner + group * kState + (t & 63) * 2;
                next_b[u]     = *reinterpret_cast<const unsigned*>(p);
                next_c[u]     = *reinterpret_cast<const unsigned*>(p + a.groups * kState);
            }
        }
#pragma unroll
        for (int u = 0; u < kStagedX; ++u) {
            const int token = u * (kThreads / 16) + (t >> 4);
            next_x[u]       = 0U;
            if (token < count)
                next_x[u] = *reinterpret_cast<const unsigned*>(columns + token * a.ldxbc +
                                                               h * kHeadDim + half + (t & 15) * 2);
        }
        next_dt = 0.0F;
        if (warp == 0 && lane < count) {
            const float v = value(a.dt[(first + start + lane) * a.lddt + h]) + bias;
            next_dt       = fmaxf(v > 20.0F ? v : log1pf(__expf(v)), a.dt_min);
            if (a.dt_max > 0.0F) next_dt = fminf(next_dt, a.dt_max);
        }
    };
    fetch(0);
    for (int start = 0; start < a.row_tokens; start += kChunk) {
        // 1. The operands and the state in two terms.
#pragma unroll
        for (int u = 0; u < kStaged; ++u) {
            const int token = u * (kThreads / 64) + (t >> 6), n = (t & 63) * 2;
            *reinterpret_cast<unsigned*>(s.b + wide(token, n)) = next_b[u];
            *reinterpret_cast<unsigned*>(s.c + wide(token, n)) = next_c[u];
        }
#pragma unroll
        for (int u = 0; u < kStagedX; ++u) {
            const int token = u * (kThreads / 16) + (t >> 4), p = (t & 15) * 2;
            s.x[narrow(p, token)]     = __ushort_as_bfloat16(next_x[u] & 0xffffU);
            s.x[narrow(p + 1, token)] = __ushort_as_bfloat16(next_x[u] >> 16);
        }
        if (warp == 0) {
            float sum = next_dt;
#pragma unroll
            for (int off = 1; off < 32; off *= 2) {
                const float left = __shfl_up_sync(0xffffffffU, sum, off);
                if (lane >= off) sum += left;
            }
            s.step[lane] = next_dt;
            s.time[lane] = sum;
            // All 32 channels use the same second multiplier for token i.
            // Keep the first multiplier separate to preserve the FP32 rounding.
            const float final_time = __shfl_sync(0xffffffffU, sum, 31);
            s.factor[lane]         = __expf(A * (final_time - sum));
        }
#pragma unroll
        for (int i = 0; i < kTiles; ++i)
#pragma unroll
            for (int e = 0; e < 4; e += 2) {
                const int at   = wide(row + g + e * 4, entry + i * 8 + two);
                const Split x0 = split(state[i][e]), x1 = split(state[i][e + 1]);
                *reinterpret_cast<unsigned*>(s.state.high + at) = pack(x0.high, x1.high);
                *reinterpret_cast<unsigned*>(s.state.low + at)  = pack(x0.low, x1.low);
            }
        __syncthreads();
        if (start + kChunk < a.row_tokens) fetch(start + kChunk);

        // 2. H C and B . C, under one load of C.
        float y[4] = {}, dot[4] = {};
#pragma unroll
        for (int k = 0; k < kState; k += 16) {
            unsigned c[2], m[4];
            load_b(s.c, wide, column, k, lane, c);
            load_a(s.state.high, wide, row, k, lane, m);
            multiply(y, m, c);
            load_a(s.state.low, wide, row, k, lane, m);
            multiply(y, m, c);
            load_a(s.b, wide, row, k, lane, m);
            multiply(dot, m, c);
        }
        const float time[2] = {s.time[column + two], s.time[column + two + 1]};
        const float end     = s.time[kChunk - 1];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int i = row + g + (e >> 1) * 8, j = column + two + (e & 1);
            y[e] *= __expf(A * time[e & 1]);
            dot[e] = i <= j ? dot[e] * s.step[i] * __expf(A * (time[e & 1] - s.time[i])) : 0.0F;
        }

        // 3. The scaled planes have their own storage. They can be written
        // before the other warps finish reading the state.
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const Split m0 = split(dot[r * 2]), m1 = split(dot[r * 2 + 1]);
            const int at = narrow(row + g + r * 8, column + two);
            *reinterpret_cast<unsigned*>(s.scaled.mix_high + at) = pack(m0.high, m1.high);
            *reinterpret_cast<unsigned*>(s.scaled.mix_low + at)  = pack(m0.low, m1.low);
        }
#pragma unroll
        for (int r = 0; r < kStagedX; ++r) {
            // A warp covers two complete rows, one word per bank.
            const int i = (t & 15) * 2, at = narrow((t >> 4) + r * (kThreads / 16), i);
            const Split a0 = split(value(s.x[at]) * s.step[i] * s.factor[i]);
            const Split a1 = split(value(s.x[at + 1]) * s.step[i + 1] * s.factor[i + 1]);
            *reinterpret_cast<unsigned*>(s.scaled.in_high + at) = pack(a0.high, a1.high);
            *reinterpret_cast<unsigned*>(s.scaled.in_low + at)  = pack(a0.low, a1.low);
        }
        const float decay = __expf(A * end);
        __syncthreads();

        // 4. The chunk's own part of y, and the state after it.
#pragma unroll
        for (int k = 0; k < kChunk; k += 16) {
            unsigned x[4], m[2];
            load_a(s.x, narrow, row, k, lane, x);
            // Each lane stored a pair of successive j in step 3. Read the
            // transposed [j][i] fragment from the [i][j] plane here.
            const int at = narrow(k + (lane & 15), column);
            ldmatrix_x2_t(m[0], m[1], smem_addr(s.scaled.mix_high + at));
            multiply(y, x, m);
            ldmatrix_x2_t(m[0], m[1], smem_addr(s.scaled.mix_low + at));
            multiply(y, x, m);
        }
#pragma unroll
        for (int i = 0; i < kTiles; ++i)
#pragma unroll
            for (int e = 0; e < 4; ++e) state[i][e] *= decay;
#pragma unroll
        for (int k = 0; k < kChunk; k += 16) {
            unsigned high[4], low[4];
            load_a(s.scaled.in_high, narrow, row, k, lane, high);
            load_a(s.scaled.in_low, narrow, row, k, lane, low);
#pragma unroll
            for (int i = 0; i < kTiles; ++i) {
                unsigned b[2];
                // B already serves B . C in token-major order. Load its 8x8 tiles
                // transposed here for x B, with one row address per token.
                const int token = k + (lane & 15);
                ldmatrix_x2_t(b[0], b[1], smem_addr(s.b + wide(token, entry + i * 8)));
                multiply(state[i], high, b);
                multiply(state[i], low, b);
            }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int p = row + g + (e >> 1) * 8, j = column + two + (e & 1);
            if (start + j < a.row_tokens)
                a.y[(first + start + j) * inner + h * kHeadDim + half + p] =
                    __float2bfloat16_rn(fmaf(d, value(s.x[narrow(p, j)]), y[e]));
        }
        __syncthreads();
    }
    if (!a.store) return;
#pragma unroll
    for (int i = 0; i < kTiles; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            store_state(states + i * 8 + (e >> 1) * 8 * kState + (e & 1), state[i][e]);
}

template <class StateT>
void launch_as(const ChunkedScanArgs& a, std::int32_t batch, cudaStream_t stream) {
    static_assert(sizeof(Shared) <= 48 * 1024);
    const dim3 grid(static_cast<unsigned>(a.heads), kHeadDim / kRows, static_cast<unsigned>(batch));
    chunked_scan_kernel<StateT><<<grid, kThreads, sizeof(Shared), stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool chunked_scan_admits(const Mamba2Geometry& g, std::int32_t row_tokens) {
    return g.state == kState && g.head_dim == kHeadDim && row_tokens >= kChunk &&
           prefill_routes_active() && !invariant_routes_active() &&
           device_class().features.mma_bf16_native;
}

void launch_chunked_scan(const ChunkedScanArgs& a, DType state, std::int32_t batch,
                         cudaStream_t stream) {
    switch (state) {
    case DType::FP32:
        return launch_as<float>(a, batch, stream);
    case DType::BF16:
        return launch_as<Bf>(a, batch, stream);
    default:
        return launch_as<__half>(a, batch, stream);
    }
}

} // namespace ninferno::ops::detail
