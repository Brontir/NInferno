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

void stock(const PlanArgs& a,cudaStream_t s){
 auto bytes=sizeof(int)*(kPlanWarps+2)*a.experts;
 if(a.experts>=256)plan_kernel<true><<<1,kPlanWarps*32,bytes,s>>>(a);
 else plan_kernel<false><<<1,kPlanWarps*32,bytes,s>>>(a);
 CU(cudaGetLastError());
}
template <int Threads>
__global__ __launch_bounds__(Threads) void vote_plan(PlanArgs a) {
    static_assert(Threads <= 512 && Threads % 32 == 0);
    constexpr int warps = Threads / 32;
    __shared__ unsigned short bins[warps][Threads];
    __shared__ unsigned bases[Threads];
    __shared__ unsigned warp_base[warps];
    __shared__ unsigned short totals[Threads];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const bool live = tid < a.assignments;
    const int id    = live ? a.ids[tid] : -1;
    // All lanes participate. The invalid tail uses a distinct id.
    // Exactly one lane owns each nonempty bin in this warp.
    const unsigned same = __match_any_sync(0xffffffffu, id);
    const int local     = __popc(same & ((1u << lane) - 1));
    for (int i = tid; i < a.zero_count; i += Threads) a.zero_tickets[i] = 0;
    for (int i = lane; i < a.experts; i += 32) bins[warp][i] = 0;
    // Zeroing and histogram writes share a warp. The prefix reads
    // all warps, so the subsequent handoff uses a CTA barrier.
    __syncwarp();
    if (live && local == 0) bins[warp][id] = __popc(same);
    __syncthreads();
    int count = 0;
    if (tid < a.experts) {
#pragma unroll
        for (int w = 0; w < warps; ++w) {
            int n        = bins[w][tid];
            bins[w][tid] = static_cast<unsigned short>(count);
            count += n;
        }
        totals[tid] = static_cast<unsigned short>(count);
    }
    const int width = a.job_columns;
    // A row of slots and its jobs are both bounded by the number
    // of assignments. Neither 16-bit field carries into the other.
    const int jobs       = count == 0 ? 0 : 1 + (count - 1) / width;
    const unsigned value = (static_cast<unsigned>(jobs) << 16) | count;
    unsigned sum         = value;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const auto v = __shfl_up_sync(0xffffffffu, sum, d);
        if (lane >= d) sum += v;
    }
    if (lane == 31) warp_base[warp] = sum;
    __syncthreads();
    // The total for each preceding warp is in its last lane.
    unsigned previous = lane < warp ? warp_base[lane] : 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    previous = __reduce_add_sync(0xffffffffu, previous);
#else
#    pragma unroll
    for (int d = 16; d; d /= 2) previous += __shfl_xor_sync(0xffffffffu, previous, d);
#endif
    const auto offset = previous + sum - value;
    if (tid < a.experts) bases[tid] = offset;
    if (tid == a.experts - 1) *a.job_total = static_cast<int>((offset + value) >> 16);
    __syncthreads();
    // Scatter the assignment once and let the first slot of
    // each job publish all three list fields, including short tails.
    if (live) {
        const auto base      = bases[id];
        const int before     = static_cast<int>(bins[warp][id]) + local;
        const int slot       = (base & 65535u) + before;
        a.slot_of[tid]       = slot;
        a.packed_token[slot] = tid / a.top_k;
        if (before % width == 0) {
            const int job     = (base >> 16) + before / width;
            a.job_expert[job] = id;
            a.job_begin[job]  = slot;
            a.job_count[job]  = min(width, static_cast<int>(totals[id]) - before);
        }
    }
}

bool vote_plan_fits(const PlanArgs& a) {
    return a.assignments > 0 && a.assignments <= 512 && a.experts <= 512;
}

void launch_vote_plan(const PlanArgs& a, cudaStream_t s) {
    const int n = std::max(a.experts, a.assignments);
    if (n <= 128)
        vote_plan<128><<<1, 128, 0, s>>>(a);
    else if (n <= 256)
        vote_plan<256><<<1, 256, 0, s>>>(a);
    else
        vote_plan<512><<<1, 512, 0, s>>>(a);
    CUDA_CHECK(cudaGetLastError());
}
}}
