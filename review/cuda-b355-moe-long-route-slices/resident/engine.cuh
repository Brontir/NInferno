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
template <int Experts>
__global__ __launch_bounds__(512) void vote_window(PlanArgs a) {
    constexpr int Threads = 512;
    constexpr int warps   = Threads / 32;
    constexpr int stripes = 4;
    // A window handles at most 32768 assignments across the grid.
    // The high half counts earlier assignments. The low half counts
    // all assignments outside this CTA. Neither count can carry.
    __shared__ unsigned side[stripes][Experts];
    __shared__ unsigned short pos[warps][Experts];
    __shared__ unsigned bases[Experts];
    __shared__ unsigned short total[Experts];
    __shared__ unsigned starts[warps];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int begin = blockIdx.x * Threads, after = begin + Threads;
    const int j         = begin + tid;
    const bool live     = j < a.assignments;
    const int id        = live ? a.ids[j] : -1;
    const unsigned same = __match_any_sync(0xffffffffu, id);
    const int rank      = __popc(same & ((1u << lane) - 1));
    if (blockIdx.x == 0)
        for (int i = tid; i < a.zero_count; i += Threads) a.zero_tickets[i] = 0;
#pragma unroll
    for (int i = tid; i < stripes * Experts; i += Threads) side[i / Experts][i % Experts] = 0;
#pragma unroll
    for (int e = lane; e < Experts; e += 32) pos[warp][e] = 0;
    __syncthreads();
    // Leaders update their warp bins, so the final scatter does
    // not have to reread IDs or advance a shared cursor.
    if (live && !rank) pos[warp][id] = __popc(same);
    for (int i = tid; i < begin; i += Threads) atomicAdd(&side[warp % stripes][a.ids[i]], 0x10001u);
    for (int i = after + tid; i < a.assignments; i += Threads)
        atomicAdd(&side[warp % stripes][a.ids[i]], 1u);
    __syncthreads();
    int count = 0;
    if (tid < a.experts) {
        unsigned all = 0;
#pragma unroll
        for (int p = 0; p < stripes; ++p) all += side[p][tid];
        const int earlier = all >> 16;
        int n             = earlier;
#pragma unroll
        for (int w = 0; w < warps; ++w) {
            int m       = pos[w][tid];
            pos[w][tid] = n;
            n += m;
        }
        count      = (all & 65535u) + (n - earlier);
        total[tid] = count;
    }
    const int width = a.job_columns;
    const int jobs  = count == 0 ? 0 : 1 + (count - 1) / width;
    // Both the slot count and job count are bounded by the same
    // assignment total, including when every job has width one.
    const unsigned value = (static_cast<unsigned>(jobs) << 16) | count;
    unsigned sum         = value;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        unsigned v = __shfl_up_sync(0xffffffffu, sum, d);
        if (lane >= d) sum += v;
    }
    if (lane == 31) starts[warp] = sum;
    __syncthreads();
    unsigned previous = lane < warp ? starts[lane] : 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    previous = __reduce_add_sync(0xffffffffu, previous);
#else
#    pragma unroll
    for (int d = 16; d; d /= 2) previous += __shfl_xor_sync(0xffffffffu, previous, d);
#endif
    const auto offset = previous + sum - value;
    if (tid < a.experts) bases[tid] = offset;
    if (blockIdx.x == 0 && tid == a.experts - 1) *a.job_total = (offset + value) >> 16;
    __syncthreads();
    if (live) {
        const unsigned base  = bases[id];
        const int index      = pos[warp][id] + rank;
        const int slot       = (base & 65535u) + index;
        a.slot_of[j]         = slot;
        a.packed_token[slot] = j / a.top_k;
        // Only the assignment at the first slot publishes each
        // job. The offset includes all preceding CTAs.
        if (index % width == 0) {
            int job           = (base >> 16) + index / width;
            a.job_expert[job] = id;
            a.job_begin[job]  = slot;
            a.job_count[job]  = min(width, static_cast<int>(total[id]) - index);
        }
    }
}

bool vote_window_fits(const PlanArgs& a) {
    return a.top_k >= 8 && a.assignments >= 16 * 512 && a.assignments <= 64 * 512 && a.experts <= 512;
}

void launch_vote_window(const PlanArgs& a, cudaStream_t stream) {
    const auto f = a.experts <= 128   ? vote_window<128>
                   : a.experts <= 256 ? vote_window<256>
                                      : vote_window<512>;
    f<<<(a.assignments + 511) / 512, 512, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}
// The last CTA absorbs an incomplete tile, keeping every segment
// large enough to hold the complete expert histogram in slot_of.
template <int Span>
__global__ __launch_bounds__(256) void route_bins(PlanArgs a) {
    __shared__ int hist[512];
    const int tid = threadIdx.x;
    const int lo  = blockIdx.x * Span;
    const int hi  = blockIdx.x + 1 == gridDim.x ? a.assignments : lo + Span;
    hist[tid] = hist[tid + 256] = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2 * Span; i += 256)
        if (lo + i + tid < hi) atomicAdd(hist + a.ids[lo + i + tid], 1);
    __syncthreads();
    for (int e = tid; e < a.experts; e += 256) a.slot_of[lo + e] = hist[e];
    for (int i = lo / Span * 256 + tid; i < a.zero_count; i += gridDim.x * 256)
        a.zero_tickets[i] = 0;
}

template <int Span>
__global__ __launch_bounds__(512) void route_prefix(PlanArgs a, int blocks) {
    __shared__ int2 sums[16];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int width = a.job_columns;
    int count       = 0;
    int before[64];
#pragma unroll
    for (int i = 0; i < 64; i++) {
        before[i] = count;
        if (tid < a.experts && i < blocks) count += a.slot_of[i * Span + tid];
    }
    const int jobs = (count + width - 1) / width;
    int x = count, y = jobs;
#pragma unroll
    for (int j = 1; j < 32; j *= 2) {
        int u = __shfl_up_sync(0xffffffffu, x, j), v = __shfl_up_sync(0xffffffffu, y, j);
        if (lane >= j) {
            x += u;
            y += v;
        }
    }
    if (lane == 31) sums[warp] = {x, y};
    __syncthreads();
    x -= count;
    y -= jobs;
#pragma unroll
    for (int w = 0; w < 15; w++) {
        int2 t = sums[w];
        if (w < warp) {
            x += t.x;
            y += t.y;
        }
    }
    if (tid >= a.experts) return;
    if (tid == a.experts - 1) *a.job_total = y + jobs;
#pragma unroll
    for (int i = 0; i < 64; i++)
        if (i < blocks) {
            auto* p = a.slot_of + i * Span + tid;
            if constexpr (Span == 1024) {
                p[0]   = int((unsigned(x) & 65535u) | (unsigned(y) << 16));
                p[512] = int((unsigned(before[i]) & 65535u) | (unsigned(count - 1) << 16));
            } else {
                p[0]    = x;
                p[512]  = y;
                p[1024] = before[i];
                p[1536] = count;
            }
        }
}

template <int Span>
__global__ __launch_bounds__(512) void route_scatter(PlanArgs a) {
    __shared__ int ranks[16][512];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int lo = blockIdx.x * Span;
    const int hi = blockIdx.x + 1 == gridDim.x ? a.assignments : lo + Span;
    for (int e = lane; e < a.experts; e += 32) ranks[warp][e] = 0;
    const int width       = (hi - lo + 15) / 16;
    const int first       = lo + warp * width;
    const int last        = min(hi, first + width);
    constexpr int entries = 2 * Span / 512;
    int ids[entries], pos[entries];
    __syncwarp();
#pragma unroll
    for (int j = 0; j < entries; j++) {
        int index       = first + j * 32 + lane;
        const int e     = index < last ? a.ids[index] : -1;
        ids[j]          = e;
        const auto mask = __match_any_sync(0xffffffffu, e);
        const int c     = __popc(mask & ((1u << lane) - 1));
        const int p     = e < 0 ? 0 : ranks[warp][e];
        __syncwarp();
        if (e >= 0 && !c) ranks[warp][e] = p + __popc(mask);
        pos[j] = p + c;
        __syncwarp();
    }
    __syncthreads();
    __shared__ int3 state[512];
    if (tid < a.experts) {
        auto* p = a.slot_of + lo + tid;
        int start;
        if constexpr (Span == 1024) {
            unsigned u = p[0], v = p[512];
            state[tid] = {int(u & 65535u), int(u >> 16), int(v >> 16) + 1};
            start      = int(v & 65535u);
        } else {
            state[tid] = {p[0], p[512], p[1536]};
            start      = p[1024];
        }
#pragma unroll
        for (int w = 0; w < 16; w++) {
            int n         = ranks[w][tid];
            ranks[w][tid] = start;
            start += n;
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < entries; j++)
        if (ids[j] >= 0) {
            int x             = first + j * 32 + lane;
            const int e       = ids[j];
            const auto info   = state[e];
            const int rel     = ranks[warp][e] + pos[j];
            const int slot    = info.x + rel;
            const int columns = a.job_columns;
            if (!(rel & (columns - 1))) {
                int job           = info.y + (rel >> (__ffs(columns) - 1));
                a.job_expert[job] = e;
                a.job_begin[job]  = slot;
                a.job_count[job]  = min(columns, info.z - rel);
            }
            a.packed_token[slot] = x / a.top_k;
            a.slot_of[x]         = slot;
        }
}

template <int Span>
void launch_tiled_plan(const PlanArgs& a, cudaStream_t stream) {
    const int blocks = a.assignments / Span;
    route_bins<Span><<<blocks, 256, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    route_prefix<Span><<<1, 512, 0, stream>>>(a, blocks);
    CUDA_CHECK(cudaGetLastError());
    route_scatter<Span><<<blocks, 512, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}
// The last CTA absorbs an incomplete tile, keeping every segment
// large enough to hold the complete expert histogram in slot_of.
template <int Span>
__global__ __launch_bounds__(256) void slice_bins(PlanArgs a) {
    __shared__ int hist[512];
    const int tid    = threadIdx.x;
    const int stride = a.assignments / gridDim.x;
    const int more   = a.assignments % gridDim.x;
    const int lo     = blockIdx.x * stride + min(int(blockIdx.x), more);
    const int hi     = lo + stride + int(int(blockIdx.x) < more);
    hist[tid] = hist[tid + 256] = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Span; i += 256)
        if (lo + i + tid < hi) atomicAdd(hist + a.ids[lo + i + tid], 1);
    __syncthreads();
    for (int e = tid; e < a.experts; e += 256) a.slot_of[lo + e] = hist[e];
    for (int i = blockIdx.x * 256 + tid; i < a.zero_count; i += gridDim.x * 256)
        a.zero_tickets[i] = 0;
}

template <int Span>
__global__ __launch_bounds__(512) void slice_prefix(PlanArgs a, int blocks) {
    __shared__ int2 sums[16];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int width = a.job_columns;
    int count       = 0;
    int before[64];
    const int stride = a.assignments / blocks, more = a.assignments % blocks;
#pragma unroll
    for (int i = 0; i < 64; i++) {
        before[i] = count;
        if (tid < a.experts && i < blocks) count += a.slot_of[i * stride + min(i, more) + tid];
    }
    const int jobs = (count + width - 1) / width;
    int x = count, y = jobs;
#pragma unroll
    for (int j = 1; j < 32; j *= 2) {
        int u = __shfl_up_sync(0xffffffffu, x, j), v = __shfl_up_sync(0xffffffffu, y, j);
        if (lane >= j) {
            x += u;
            y += v;
        }
    }
    if (lane == 31) sums[warp] = {x, y};
    __syncthreads();
    x -= count;
    y -= jobs;
#pragma unroll
    for (int w = 0; w < 15; w++) {
        int2 t = sums[w];
        if (w < warp) {
            x += t.x;
            y += t.y;
        }
    }
    if (tid >= a.experts) return;
    if (tid == a.experts - 1) *a.job_total = y + jobs;
#pragma unroll
    for (int i = 0; i < 64; i++)
        if (i < blocks) {
            auto* p = a.slot_of + i * stride + min(i, more) + tid;
            if constexpr (Span == 1024) {
                p[0]   = int((unsigned(x) & 65535u) | (unsigned(y) << 16));
                p[512] = int((unsigned(before[i]) & 65535u) | (unsigned(count - 1) << 16));
            } else {
                p[0]    = x;
                p[512]  = y;
                p[1024] = before[i];
                p[1536] = count;
            }
        }
}

template <int Span>
__global__ __launch_bounds__(512) void slice_scatter(PlanArgs a) {
    __shared__ int ranks[16][512];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int stride = a.assignments / gridDim.x;
    const int more   = a.assignments % gridDim.x;
    const int lo     = blockIdx.x * stride + min(int(blockIdx.x), more);
    const int hi     = lo + stride + int(int(blockIdx.x) < more);
    for (int e = lane; e < a.experts; e += 32) ranks[warp][e] = 0;
    const int width       = (hi - lo + 15) / 16;
    const int first       = lo + warp * width;
    const int last        = min(hi, first + width);
    constexpr int entries = Span / 512;
    int ids[entries], pos[entries];
    __syncwarp();
#pragma unroll
    for (int j = 0; j < entries; j++) {
        int index       = first + j * 32 + lane;
        const int e     = index < last ? a.ids[index] : -1;
        ids[j]          = e;
        const auto mask = __match_any_sync(0xffffffffu, e);
        const int c     = __popc(mask & ((1u << lane) - 1));
        const int p     = e < 0 ? 0 : ranks[warp][e];
        __syncwarp();
        if (e >= 0 && !c) ranks[warp][e] = p + __popc(mask);
        pos[j] = p + c;
        __syncwarp();
    }
    __syncthreads();
    __shared__ int3 state[512];
    if (tid < a.experts) {
        auto* p = a.slot_of + lo + tid;
        int start;
        if constexpr (Span == 1024) {
            unsigned u = p[0], v = p[512];
            state[tid] = {int(u & 65535u), int(u >> 16), int(v >> 16) + 1};
            start      = int(v & 65535u);
        } else {
            state[tid] = {p[0], p[512], p[1536]};
            start      = p[1024];
        }
#pragma unroll
        for (int w = 0; w < 16; w++) {
            int n         = ranks[w][tid];
            ranks[w][tid] = start;
            start += n;
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < entries; j++)
        if (ids[j] >= 0) {
            int x             = first + j * 32 + lane;
            const int e       = ids[j];
            const auto info   = state[e];
            const int rel     = ranks[warp][e] + pos[j];
            const int slot    = info.x + rel;
            const int columns = a.job_columns;
            if (!(rel & (columns - 1))) {
                int job           = info.y + (rel >> (__ffs(columns) - 1));
                a.job_expert[job] = e;
                a.job_begin[job]  = slot;
                a.job_count[job]  = min(columns, info.z - rel);
            }
            a.packed_token[slot] = x / a.top_k;
            a.slot_of[x]         = slot;
        }
}

template <int Span>
void launch_balanced_plan(const PlanArgs& a, cudaStream_t stream) {
    const int blocks = std::min(64, a.assignments / 2048);
    slice_bins<Span><<<blocks, 256, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    slice_prefix<Span><<<1, 512, 0, stream>>>(a, blocks);
    CUDA_CHECK(cudaGetLastError());
    slice_scatter<Span><<<blocks, 512, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}
}}
