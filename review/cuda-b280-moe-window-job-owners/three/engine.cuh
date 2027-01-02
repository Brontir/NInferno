// Routing kernels of the generic MoE Op: top-k selection, the expert-major slot plan with its job
// list, and the weighted combine. Every one is deterministic: the selection breaks exact ties
// toward the lower expert id, the plan orders an expert's slots by assignment (token-major, then
// rank), and the combine adds a token's experts in rank order.
#include "ops/moe/moe_route.cuh"
#include "ops/moe/moe_route_short.cuh"

#include "core/per_device.h"
#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/arch_limits.h"
#include "ops/moe/moe_internal.h"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninferno::ops::detail::moe {
namespace {

constexpr int kSelectWarps    = 8;
// Warps that plan a short call: one assignment a lane, 16 tokens of top-8.
constexpr int kPlanShortWarps = 4;
// A combine CTA covers 64 runs of eight features of one token: a token of 2048..2816 features
// spreads over four to six CTAs instead of one.
constexpr int kCombineThreads = 64;
// Experts whose runs a thread has in flight before it sums them.
constexpr int kCombineBatch = 8;

template <bool Distributed>
__global__ __launch_bounds__(kPlanWarps * 32) void plan_kernel(PlanArgs a) {
    extern __shared__ int plan_smem[];
    plan_body<kPlanWarps, Distributed>(a, plan_smem);
}

template <int Warps>
__global__ __launch_bounds__(Warps * 32) void plan_windows(PlanArgs a, int span) {
    extern __shared__ int plan_smem[];
    plan_body<Warps, true, true>(a, plan_smem, span);
}

// Bound repeated reads at 32 per assignment regardless of sequence length.
// Each of the middle warps owns an integral number of 32-lane rounds.
constexpr int kMaxWindows = 32;

template <int Warps>
void launch_windows(const PlanArgs& a, cudaStream_t stream) {
    constexpr int lanes = 32 * (Warps / 2);
    constexpr int round = kMaxWindows * lanes;
    const int span      = 32 * ((a.assignments + round - 1) / round);
    const int extent    = span * (Warps / 2);
    const int grid      = (a.assignments + extent - 1) / extent;
    const auto bytes    = sizeof(int) * (Warps + 2) * a.experts;
    plan_windows<Warps><<<grid, Warps * 32, bytes, stream>>>(a, span);
    CUDA_CHECK(cudaGetLastError());
}

void stock(const PlanArgs& a,cudaStream_t s){
 constexpr int lanes=32*(kPlanWarps/2);
 if(a.experts<=lanes&&a.assignments>=kMaxWindows*lanes)return launch_windows<2*kPlanWarps>(a,s);
 return launch_windows<kPlanWarps>(a,s);
}
struct Parts {
    int span, extra, count;

    __device__ int base(int i) const { return i * span + min(extra, i); }
};

template <int Threads>
__global__ __launch_bounds__(256) void count_ranges(PlanArgs a, Parts p) {
    __shared__ int hist[256];
    const int tid = threadIdx.x;
    const int lo = p.base(blockIdx.x), hi = p.base(blockIdx.x + 1);
    hist[tid] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Threads; j += 256)
        if (lo + tid + j < hi) atomicAdd(hist + a.ids[lo + tid + j], 1);
    __syncthreads();
    if (tid < a.experts) a.slot_of[lo + tid] = hist[tid];
    for (int i = blockIdx.x * 256 + tid; i < a.zero_count; i += gridDim.x * 256)
        a.zero_tickets[i] = 0;
}

__global__ __launch_bounds__(256) void prefix_ranges(PlanArgs a, Parts p) {
    __shared__ unsigned totals[8];
    const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
    int count = 0;
    if (e < a.experts) {
#pragma unroll 8
        for (int tile = 0; tile < p.count; ++tile) {
            int& x = a.slot_of[p.base(tile) + e];
            int b  = x;
            x      = count;
            count += b;
        }
    }
    const int width = a.job_columns;
    const int jobs  = count == 0 ? 0 : 1 + (count - 1) / width;
    unsigned value  = (static_cast<unsigned>(jobs) << 16) | count;
    unsigned sum    = value;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        unsigned v = __shfl_up_sync(0xffffffffu, sum, d);
        if (lane >= d) sum += v;
    }
    if (lane == 31) totals[warp] = sum;
    __syncthreads();
    unsigned previous = 0;
#pragma unroll
    for (int i = 0; i < 7; ++i)
        if (i < warp) previous += totals[i];
    unsigned offset = previous + sum - value;
    if (e == a.experts - 1) *a.job_total = (offset + value) >> 16;
    if (e >= a.experts) return;
    const int start = offset & 65535;
#pragma unroll 8
    for (int tile = 0; tile < p.count; ++tile) a.slot_of[p.base(tile) + e] += start;
    for (int j = 0; j < jobs; ++j) {
        int job           = (offset >> 16) + j;
        a.job_expert[job] = e;
        a.job_begin[job]  = start + j * width;
        a.job_count[job]  = min(width, count - j * width);
    }
}

template <int Threads>
__global__ __launch_bounds__(Threads) void scatter_ranges(PlanArgs a, Parts p) {
    __shared__ unsigned short pos[Threads / 32][256];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int lo = p.base(blockIdx.x), hi = p.base(blockIdx.x + 1);
    bool live     = lo + tid < hi;
    int id        = live ? a.ids[lo + tid] : -1;
    unsigned same = __match_any_sync(0xffffffffu, id);
    int intra     = __popc(same & ((1u << lane) - 1));
#pragma unroll
    for (int j = lane; j < 256; j += 32) pos[warp][j] = 0;
    __syncwarp();
    if (live && !intra) pos[warp][id] = __popc(same);
    __syncthreads();
    if (tid < a.experts) {
        int start = a.slot_of[lo + tid];
#pragma unroll
        for (int w = 0; w < Threads / 32; ++w) {
            int n       = pos[w][tid];
            pos[w][tid] = start;
            start += n;
        }
    }
    __syncthreads();
    if (live) {
        int slot             = pos[warp][id] + intra;
        a.slot_of[lo + tid]  = slot;
        a.packed_token[slot] = (lo + tid) / a.top_k;
    }
}

template <int Threads>
void strip(const PlanArgs& a, cudaStream_t stream) {
    const int n = (a.assignments + Threads - 1) / Threads;
    Parts p{a.assignments / n, a.assignments % n, n};
    count_ranges<Threads><<<n, 256, 0, stream>>>(a, p);
    CUDA_CHECK(cudaGetLastError());
    prefix_ranges<<<1, 256, 0, stream>>>(a, p);
    CUDA_CHECK(cudaGetLastError());
    scatter_ranges<Threads><<<n, Threads, 0, stream>>>(a, p);
    CUDA_CHECK(cudaGetLastError());
}
}}
