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

template <int PerLane>
__global__ __launch_bounds__(kSelectWarps * 32) void select_kernel(SelectArgs a) {
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int token = static_cast<int>(blockIdx.x) * kSelectWarps + (static_cast<int>(threadIdx.x) >> 5);
    if (token >= a.tokens) return;
    select_token_lanes<PerLane, true>(a, token, lane);
}

// Four independent rows per block. A full lane removes the expert
// bounds in the standalone selector and eight picks unroll the winner
// loop. Keep the existing ranks, sorting network and all reductions.
constexpr int kEightWarps = 4;

template <int PerLane, bool Plain>
__global__ __launch_bounds__(kEightWarps * 32) void select_eight_kernel(SelectArgs a) {
    const int token = static_cast<int>(blockIdx.x) * kEightWarps + (threadIdx.x >> 5);
    if (token >= a.tokens) return;
    a.experts = 32 * PerLane;
    a.top_k   = 8;
    if constexpr (Plain) {
        a.sigmoid        = 0;
        a.selection_bias = nullptr;
        a.expert_scale   = nullptr;
    }
    select_token_lanes<PerLane, true>(a, token, threadIdx.x & 31);
}

// Use one staged score row per warp. A standalone call does not
// need the fused planner's assignment words.
__global__ __launch_bounds__(kEightWarps * 32) void select_score_kernel(SelectArgs a) {
    const int warp  = threadIdx.x / 32;
    const int token = blockIdx.x * kEightWarps + warp;
    if (token >= a.tokens) return;
    __shared__ unsigned row[kEightWarps][kWideExperts];
    select_token_lanes<16, true, true>(a, token, threadIdx.x & 31, nullptr, row[warp]);
}
template <bool Distributed>
__global__ __launch_bounds__(kPlanWarps * 32) void plan_kernel(PlanArgs a) {
    extern __shared__ int plan_smem[];
    plan_body<kPlanWarps, Distributed>(a, plan_smem);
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

// A 64-way partition smaller than the long plan's 2048-word floor.
// Preserve 17-bit positions but store the relative job coordinate
// instead of four absolute bases. At top eight each tile owns at
// least 512 inverse-map words, exactly two per expert.
__device__ __forceinline__ int compact_start(int n, int part) { return n * part / 64; }

__global__ __launch_bounds__(256) void count_compact_tiles(PlanArgs a) {
    __shared__ int hist[256];
    const int tid   = threadIdx.x;
    const int first = compact_start(a.assignments, blockIdx.x);
    const int after = compact_start(a.assignments, blockIdx.x + 1);
    hist[tid]       = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2048; i += 256) {
        const int row = first + i + tid;
        if (row < after) atomicAdd(hist + a.ids[row], 1);
    }
    __syncthreads();
    a.slot_of[first + tid] = hist[tid];
    for (int i = blockIdx.x * 256 + tid; i < a.zero_count; i += 64 * 256) a.zero_tickets[i] = 0;
}

// Each of four lanes per expert loads 16 tile counts. All inputs
// are consumed before that storage is reused for job coordinates.
__global__ __launch_bounds__(1024) void compact_prefix(PlanArgs a) {
    __shared__ int counts[4][256];
    __shared__ int2 sums[8];
    const int tid = threadIdx.x, e = tid % 256, part = tid / 256;
    const int lane = e % 32, warp = e / 32;
    const int width = a.job_columns;
    int positions[16], before[16];
    int running = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        positions[i] = compact_start(a.assignments, 16 * part + i) + e;
        before[i]    = running;
        running += a.slot_of[positions[i]];
    }
    counts[part][e] = running;
    __syncthreads();
    int total = 0, prior = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int n = counts[p][e];
        total += n;
        if (p < part) prior += n;
    }
    const int jobs = (total + width - 1) >> (__ffs(width) - 1);
    int slots = total, tasks = jobs;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const int x = __shfl_up_sync(0xffffffffu, slots, d);
        const int y = __shfl_up_sync(0xffffffffu, tasks, d);
        if (lane >= d) {
            slots += x;
            tasks += y;
        }
    }
    if (part == 0 && lane == 31) sums[warp] = {slots, tasks};
    __syncthreads();
    slots -= total;
    tasks -= jobs;
#pragma unroll
    for (int w = 0; w < 7; ++w) {
        if (w < warp) {
            slots += sums[w].x;
            tasks += sums[w].y;
        }
    }
    if (tid == 255) *a.job_total = tasks + jobs;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int prefix = prior + before[i];
        // At most 131071 slots and 16640 jobs, including partial
        // jobs. Keep the remaining count in full even for repeated IDs.
        const unsigned job            = tasks + (prefix >> (__ffs(width) - 1));
        a.slot_of[positions[i]]       = static_cast<int>((job << 17) | (slots + prefix));
        a.slot_of[positions[i] + 256] = ((total - prefix) << 6) | (prefix & (width - 1));
    }
}

template <int Rounds>
__global__ __launch_bounds__(512) void emit_compact_tiles(PlanArgs a) {
    __shared__ unsigned short ranks[16][256];
    __shared__ int2 metadata[256];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int start = compact_start(a.assignments, blockIdx.x);
    const int after = compact_start(a.assignments, blockIdx.x + 1);
    const int begin = start + warp * (Rounds * 32);
    if (tid < 256) metadata[tid] = {a.slot_of[start + tid], a.slot_of[start + tid + 256]};
#pragma unroll
    for (int i = lane; i < 256; i += 32) ranks[warp][i] = 0;
    __syncwarp();
    int ids[Rounds], positions[Rounds];
#pragma unroll
    for (int j = 0; j < Rounds; ++j) {
        const int pos   = begin + 32 * j + lane;
        const int e     = pos < after ? a.ids[pos] : -1;
        ids[j]          = e;
        const auto mask = __match_any_sync(0xffffffffu, e);
        const int rank  = __popc(mask & ((1u << lane) - 1));
        const int local = e >= 0 ? ranks[warp][e] : 0;
        __syncwarp();
        if (e >= 0 && !rank) ranks[warp][e] = local + __popc(mask);
        positions[j] = local + rank;
        __syncwarp();
    }
    __syncthreads();
    if (tid < 256) {
        int base = 0;
#pragma unroll
        for (int w = 0; w < 16; ++w) {
            const int count = ranks[w][tid];
            ranks[w][tid]   = base;
            base += count;
        }
    }
    __syncthreads();
    const int width = a.job_columns;
#pragma unroll
    for (int j = 0; j < Rounds; ++j) {
        const int e = ids[j];
        if (e < 0) continue;
        const int row   = begin + 32 * j + lane;
        const int local = ranks[warp][e] + positions[j];
        const int2 v    = metadata[e];
        const int slot  = (v.x & 131071) + local;
        const int col   = (v.y & 63) + local;
        if (!(col & (width - 1))) {
            const int job     = (static_cast<unsigned>(v.x) >> 17) + (col >> (__ffs(width) - 1));
            a.job_expert[job] = e;
            a.job_begin[job]  = slot;
            a.job_count[job]  = min(width, (v.y >> 6) - local);
        }
        a.packed_token[slot] = row / 8;
        a.slot_of[row]       = slot;
    }
}

void launch_compact_tiles(const PlanArgs& a, cudaStream_t s) {
    count_compact_tiles<<<64, 256, 0, s>>>(a);
    CUDA_CHECK(cudaGetLastError());
    compact_prefix<<<1, 1024, 0, s>>>(a);
    CUDA_CHECK(cudaGetLastError());
    if (a.assignments <= 65536) {
        emit_compact_tiles<2><<<64, 512, 0, s>>>(a);
    } else {
        emit_compact_tiles<4><<<64, 512, 0, s>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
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
    // Few choices per token can concentrate updates on the same counters.
    return a.top_k >= 8 && a.assignments >= 16 * 512 && a.assignments <= 64 * 512 &&
           a.experts <= 512;
}

void launch_vote_window(const PlanArgs& a, cudaStream_t stream) {
    const auto f = a.experts <= 128   ? vote_window<128>
                   : a.experts <= 256 ? vote_window<256>
                                      : vote_window<512>;
    f<<<(a.assignments + 511) / 512, 512, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

// Equalize 64 independent segments, keeping every segment
// large enough to hold the complete expert histogram in slot_of.
template <int Span>
__global__ __launch_bounds__(256) void route_bins(PlanArgs a) {
    __shared__ int hist[512];
    const int tid    = threadIdx.x;
    const int stride = a.assignments / 64;
    const int more   = a.assignments % 64;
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

// One lane per expert retains its prefixes across the block scan.
// Four words per expert encode global slot and job bases, the
// preceding assignment count and total count in this expert.
__global__ __launch_bounds__(512) void route_prefix(PlanArgs a) {
    __shared__ int2 sums[16];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int width = a.job_columns;
    int count       = 0;
    int before[64];
    const int stride = a.assignments / 64, more = a.assignments % 64;
#pragma unroll
    for (int i = 0; i < 64; i++) {
        before[i] = count;
        if (tid < a.experts) count += a.slot_of[i * stride + min(i, more) + tid];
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
    for (int i = 0; i < 64; i++) {
        auto* p = a.slot_of + i * stride + min(i, more) + tid;

        p[0]    = x;
        p[512]  = y;
        p[1024] = before[i];
        p[1536] = count;
    }
}

template <int Span>
__global__ __launch_bounds__(512) void route_scatter(PlanArgs a) {
    __shared__ int ranks[16][512];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int stride = a.assignments / 64;
    const int more   = a.assignments % 64;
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
    // Every CTA reads its entire metadata before its own slot_of
    // segment can become output. No other CTA reads this segment.
    __shared__ int3 state[512];
    if (tid < a.experts) {
        auto* p = a.slot_of + lo + tid;
        int start;

        state[tid] = {p[0], p[512], p[1536]};
        start      = p[1024];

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
            // The first assignment of each job is its unique writer.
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
    static_assert(Span == 4096 || Span == 8192);
    // The host ensures that each segment holds at least 2048 entries.
    constexpr int blocks = 64;
    route_bins<Span><<<blocks, 256, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    route_prefix<<<1, 512, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    route_scatter<Span><<<blocks, 512, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

// A call of at most kPlanWarps tokens selects and plans in one CTA, one launch fewer: warp t
// selects token t as select_kernel's warp does, and after the barrier the CTA plans, up to 128
// assignments as a short call does (plan_short), more as plan_kernel does.
__global__ __launch_bounds__(kPlanWarps * 32) void select_plan_kernel(SelectArgs s, PlanArgs p) {
    extern __shared__ __align__(16) int plan_smem[];
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (warp < s.tokens) select_token(s, warp, lane);
    __syncthreads();
    if (p.assignments > kPlanShortWarps * 32) {
        plan_body<kPlanWarps>(p, plan_smem);
        return;
    }
    if (tid < p.assignments) plan_smem[tid] = p.ids[tid] | ((tid / p.top_k) << 16);
    plan_short<kPlanShortWarps>(p, warp, lane, plan_smem,
                                reinterpret_cast<unsigned*>(plan_smem + kPlanShortWarps * 32));
}

// plan_short needs 32 assignment words and 16 ballot words per planning warp.
// Selection owns the rest, one row of ranks or scores per token. All 16 rows still fit in 48 KiB.
constexpr int kWidePlanWords = (32 + 16) * kPlanShortWarps;

constexpr std::size_t wide_shared_bytes(int tokens) {
    return kWidePlanWords * sizeof(int) + tokens * kWideExperts * sizeof(unsigned);
}

static_assert(wide_shared_bytes(kPlanWarps) <= kStaticSharedBytesPerBlock);

// Distribute a row across a power of two warps. Only the maximum reduction
// crosses warps. The selecting warp still sums the original sixteen values per
// lane and uses the same butterfly, including the final ordered renormalization.
template <int PerRow>
__device__ __forceinline__ void stage_softmax(const SelectArgs& s, int tid, int* peaks,
                                              unsigned* scores) {
    static_assert(PerRow > 0 && (PerRow & (PerRow - 1)) == 0);
    constexpr int stride = 32 * PerRow;
    constexpr int items  = kWideExperts / stride;
    const int token = tid / stride, slot = tid % stride;
    float values[items];
    float peak = -CUDART_INF_F;
#pragma unroll
    for (int j = 0; j < items; ++j) {
        const int e = slot + j * stride;
        const float u =
            token < s.tokens && e < s.experts ? s.logits[token * s.experts + e] : -CUDART_INF_F;
        values[j] = u;
        peak      = fmaxf(peak, u);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffU, peak, o));
    if ((tid & 31) == 0) peaks[tid / 32] = __float_as_int(peak);
    __syncthreads();
    peak = __int_as_float(peaks[token * PerRow + tid % PerRow]);
#pragma unroll
    for (int o = PerRow / 2; o; o >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffU, peak, o));
    if (token < s.tokens) {
#pragma unroll
        for (int j = 0; j < items; ++j) {
            scores[token * kWideExperts + slot + stride * j] =
                __float_as_uint(expf(values[j] - peak));
        }
    }
}

template <int Warps, bool SigmoidWindow, int ScoreWarps, typename... Projected>
__device__ __forceinline__ void wide_plan_body(SelectArgs s, PlanArgs p, Projected... projected) {
    static_assert(Warps >= kPlanShortWarps);
    constexpr bool Prepared = ScoreWarps != 0;
    static_assert(sizeof...(Projected) == 1 ? SigmoidWindow : !(Prepared && SigmoidWindow));
    static_assert(!Prepared || ScoreWarps <= Warps);
    extern __shared__ __align__(16) int plan_smem[];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    auto* scores = reinterpret_cast<unsigned*>(plan_smem + kWidePlanWords);
    if constexpr (sizeof...(Projected) != 0) {
        pdl::wait_for_dependencies();
        s.sigmoid = 1;
    }
    if constexpr (Prepared && !SigmoidWindow) {
        s.sigmoid = 0;
        stage_softmax<ScoreWarps>(s, tid, plan_smem, scores);
        __syncthreads();
    } else if constexpr (Prepared) {
        // For up to four scores per lane, share the sigmoid work across the CTA.
        // Each warp later selects from its own row in the existing scratch.
        const auto* input = (projected, ...);
        for (int i = tid; i < s.tokens * kWideExperts; i += Warps * 32) {
            const int token = i / kWideExperts, e = i % kWideExperts;
            if (e < s.experts) {
                const float v = __bfloat162float(input[token * s.experts + e]);
                scores[i]     = __float_as_uint(1.0F / (1.0F + expf(-v)));
            }
        }
        __syncthreads();
    }
    if (warp < s.tokens) {
        if constexpr (sizeof...(Projected) != 0) {
            select_token_lanes<16, false, true, true, Prepared>(ProjectedRow{s, (projected, ...)},
                                                                warp, lane, plan_smem,
                                                                scores + warp * kWideExperts);
        } else {
            select_token_lanes<16, false, true, SigmoidWindow, Prepared>(
                s, warp, lane, plan_smem, scores + warp * kWideExperts);
        }
    }
    __syncthreads();
    auto* workspace = reinterpret_cast<unsigned*>(plan_smem + kPlanShortWarps * 32);
    if (p.assignments <= 32) {
        plan_short<1>(p, warp, lane, plan_smem, workspace);
    } else if (p.assignments <= 64) {
        plan_short<2>(p, warp, lane, plan_smem, workspace);
    } else {
        plan_short<kPlanShortWarps>(p, warp, lane, plan_smem, workspace);
    }
}

template <int Warps, bool SigmoidWindow = false, int ScoreWarps = 0, typename... Projected>
__global__ __launch_bounds__(Warps * 32) void select_plan_wide_kernel(SelectArgs s, PlanArgs p,
                                                                      Projected... projected) {

    wide_plan_body<Warps, SigmoidWindow, ScoreWarps>(s, p, projected...);
}

// Block zero reads the projected logits and writes the expert plan.
// The other CTAs only pack the (different) expert input. There is
// no cross-CTA communication. Each path waits for the input producer
// and neither path signals completion ahead of its final stores.
struct ProjectedPack {
    const __nv_bfloat16* input;
    std::int8_t* codes;
    float* scales;
    float* sums;
    int ldx, k, ld, lanes, group;
};

template <int Warps, int ScoreWarps>
__global__ __launch_bounds__(Warps * 32) void packed_plan(SelectArgs s, PlanArgs p,
                                                          const __nv_bfloat16* scores,
                                                          ProjectedPack q) {
    if (blockIdx.x == 0) {
        wide_plan_body<Warps, true, ScoreWarps>(s, p, scores);
        return;
    }
    pdl::wait_for_dependencies();
    const auto task = static_cast<std::int64_t>(blockIdx.x - 1) * blockDim.x + threadIdx.x;
    if (task < static_cast<std::int64_t>(s.tokens) * (q.ld / 32)) {
        quantize_x_task(q.input, q.ldx, q.k, q.ld, task, q.codes, q.scales, q.sums, q.lanes,
                        q.group);
    }
}

// The same for at most 32 C experts and top-k 8 (moe_route_short.cuh).
template <int C, bool Single>
__global__ __launch_bounds__(kPlanWarps * 32) void route_short_kernel(SelectArgs s, PlanArgs p) {
    extern __shared__ __align__(16) unsigned char route_smem[];
    pdl::wait_for_dependencies();
    route_short<C, kPlanShortWarps, false, Single>(s, p, static_cast<int>(threadIdx.x) >> 5,
                                                   static_cast<int>(threadIdx.x) & 31, route_smem);
}

template <int C>
void launch_route_short(const SelectArgs& select, const PlanArgs& plan, cudaStream_t stream,
                        bool pdl) {
    static_assert(route_short_smem_bytes<C, kPlanShortWarps>(kPlanWarps) <=
                  kStaticSharedBytesPerBlock);
    const std::size_t smem = route_short_smem_bytes<C, kPlanShortWarps>(select.tokens);
    const bool single      = plan.assignments <= 32 && plan.job_columns >= select.tokens;
    const auto kernel      = single ? route_short_kernel<C, true> : route_short_kernel<C, false>;
    CUDA_CHECK(pdl::launch({dim3(1), dim3(kPlanWarps * 32), smem, stream}, pdl, true, kernel,
                           select, plan));
}

// Grid (token, run of 64 * 8 features); each thread owns one run of eight features. It issues
// the loads of up to kCombineBatch experts' runs before it sums them, in k order: the sums of the
// loop that loaded one run at a time, the same bytes (one CTA per token with a load per k waited
// on L2 eight times; Qwen3.6-35B 1.86 -> 1.40 us, Nemotron 2.48 -> 1.36 us, Gemma 4 26B 2.31 ->
// 1.22 us in a graph, RTX 5090).
template <int FixedK>
__global__ __launch_bounds__(kCombineThreads) void combine_kernel(CombineArgs a) {
    const int top_k = FixedK != 0 ? FixedK : a.top_k;
    // CombineArgs::pdl: y comes from the down stage.
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int t = static_cast<int>(blockIdx.x);
    const int h =
        (static_cast<int>(blockIdx.y) * kCombineThreads + static_cast<int>(threadIdx.x)) * 8;
    if (h >= a.hidden) return;
    const auto* y    = static_cast<const __nv_bfloat16*>(a.y);
    auto* out        = static_cast<__nv_bfloat16*>(a.out) + static_cast<std::int64_t>(t) * a.hidden;
    const int* slots     = a.slot_of + static_cast<std::int64_t>(t) * top_k;
    const float* weights = a.weights + static_cast<std::int64_t>(t) * top_k;
    uint4 shared{};
    uint4 residual{};
    if (a.shared != nullptr) {
        shared = *reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(a.shared) +
                                                 static_cast<std::int64_t>(t) * a.hidden + h);
    }
    if (a.add_residual) residual = *reinterpret_cast<const uint4*>(out + h);
    float gate = 1.0F;
    if (a.shared_gate != nullptr) {
        const float l = __bfloat162float(static_cast<const __nv_bfloat16*>(a.shared_gate)[t]);
        gate          = 1.0F / (1.0F + expf(-l));
    }
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k0 = 0; k0 < top_k; k0 += kCombineBatch) {
        uint4 raw[kCombineBatch];
        float w[kCombineBatch];
#pragma unroll
        for (int i = 0; i < kCombineBatch; ++i) {
            if (k0 + i < top_k) {
                w[i]   = weights[k0 + i];
                raw[i] = *reinterpret_cast<const uint4*>(
                    y + static_cast<std::int64_t>(slots[k0 + i]) * a.hidden + h);
            }
        }
#pragma unroll
        for (int i = 0; i < kCombineBatch; ++i) {
            if (k0 + i < top_k) {
                const auto* v = reinterpret_cast<const __nv_bfloat162*>(&raw[i]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(v[j]);
                    acc[2 * j]     = fmaf(w[i], f.x, acc[2 * j]);
                    acc[2 * j + 1] = fmaf(w[i], f.y, acc[2 * j + 1]);
                }
            }
        }
    }
    if (a.shared != nullptr) {
        const auto* v = reinterpret_cast<const __nv_bfloat162*>(&shared);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(v[j]);
            acc[2 * j]     = fmaf(gate, f.x, acc[2 * j]);
            acc[2 * j + 1] = fmaf(gate, f.y, acc[2 * j + 1]);
        }
    }
    if (a.add_residual) {
        const auto* r = reinterpret_cast<const __nv_bfloat162*>(&residual);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(r[j]);
            acc[2 * j] += f.x;
            acc[2 * j + 1] += f.y;
        }
    }
    uint4 packed;
    auto* o = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
    *reinterpret_cast<uint4*>(out + h) = packed;
}

// The slot map permutes all T*K physical expert rows. At T1 each lane stages
// its own column and may exit on a partial strip. At T2-4 each warp stages K
// independent rows for the CTA, then reads any of the T*K rows for one token
// in rank order. Only full 64-feature strips take this exchange.
template <int K, bool Multi>
__global__ __launch_bounds__(Multi ? 128
                                   : kCombineThreads) void combine_strip_kernel(CombineArgs a) {
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    constexpr int stride = Multi ? 32 : kCombineThreads;
    const int thread     = static_cast<int>(threadIdx.x);
    const int tid        = Multi ? thread % stride : thread;
    const int token      = Multi ? thread / stride : 0;
    const int h          = (static_cast<int>(blockIdx.x) * stride + tid) * 2;
    if constexpr (!Multi) {
        if (h >= a.hidden) return;
    }
    const int offset = token * a.hidden + h;
    const auto* y    = static_cast<const __nv_bfloat16*>(a.y);
    auto* out        = static_cast<__nv_bfloat16*>(a.out) + offset;
    __nv_bfloat162 shared{}, residual{};
    if (a.shared != nullptr) {
        const auto* x = static_cast<const __nv_bfloat16*>(a.shared) + offset;
        shared        = *reinterpret_cast<const __nv_bfloat162*>(x);
    }
    if (a.add_residual) residual = *reinterpret_cast<const __nv_bfloat162*>(out);
    const float logit =
        a.shared_gate != nullptr
            ? __bfloat162float(static_cast<const __nv_bfloat16*>(a.shared_gate)[token])
            : 0.0F;
    int slot[K];
    float weight[K];
#pragma unroll
    for (int i = 0; i < K; ++i) {
        slot[i]   = a.slot_of[token * K + i];
        weight[i] = a.weights[token * K + i];
    }
    extern __shared__ __nv_bfloat162 pairs[];
#pragma unroll
    for (int i = 0; i < K; ++i) {
        pairs[stride * (token * K + i) + tid] =
            *reinterpret_cast<const __nv_bfloat162*>(y + (token * K + i) * a.hidden + h);
    }
    const float gate = a.shared_gate != nullptr ? 1.0F / (1.0F + expf(-logit)) : 1.0F;
    if constexpr (Multi) __syncthreads();
    float lo = 0.0F, hi = 0.0F;
#pragma unroll
    for (int i = 0; i < K; ++i) {
        const auto v = __bfloat1622float2(pairs[stride * slot[i] + tid]);
        lo           = fmaf(weight[i], v.x, lo);
        hi           = fmaf(weight[i], v.y, hi);
    }
    if (a.shared != nullptr) {
        const auto v = __bfloat1622float2(shared);
        lo           = fmaf(gate, v.x, lo);
        hi           = fmaf(gate, v.y, hi);
    }
    if (a.add_residual) {
        const auto v = __bfloat1622float2(residual);
        lo += v.x;
        hi += v.y;
    }
    *reinterpret_cast<__nv_bfloat162*>(out) = __floats2bfloat162_rn(lo, hi);
}

template <bool Multi>
void launch_combine_strip(const CombineArgs& args, cudaStream_t stream) {
    static const auto kernels =
        std::array{combine_strip_kernel<9, Multi>,  combine_strip_kernel<10, Multi>,
                   combine_strip_kernel<11, Multi>, combine_strip_kernel<12, Multi>,
                   combine_strip_kernel<13, Multi>, combine_strip_kernel<14, Multi>,
                   combine_strip_kernel<15, Multi>, combine_strip_kernel<16, Multi>};
    const auto kernel      = kernels[args.top_k - 9];
    constexpr int stride   = Multi ? 32 : kCombineThreads;
    const unsigned threads = Multi ? 32 * args.tokens : kCombineThreads;
    const unsigned blocks  = (args.hidden / 2 + stride - 1) / stride;
    const std::size_t smem = sizeof(__nv_bfloat162) * threads * args.top_k;
    if (args.pdl != 0) {
        CUDA_CHECK(
            pdl::launch_dependent({dim3(blocks), dim3(threads), smem, stream}, kernel, args));
        return;
    }
    kernel<<<blocks, threads, smem, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <int K>
void launch_combine_k(const CombineArgs& args, cudaStream_t stream) {
    if constexpr (K == 0) {
        if (args.top_k > 8 && args.top_k <= 16) {
            // Bound every physical row address.
            constexpr int limit = std::numeric_limits<int>::max() / 16;
            if (args.tokens == 1 && args.hidden <= limit) {
                return launch_combine_strip<false>(args, stream);
            }
            // On longer strips a direct gather can hide the slot read. Limit
            // the exchange to 64 KiB of expert outputs per token, including
            // the boundary. This also keeps T*K*H within signed int.
            constexpr int max_pairs = 64 * 1024 / sizeof(__nv_bfloat162);
            const auto pairs        = static_cast<std::int64_t>(args.hidden / 2) * args.top_k;
            if (args.tokens >= 2 && args.tokens <= 4 && args.hidden % 64 == 0 &&
                pairs <= max_pairs) {
                return launch_combine_strip<true>(args, stream);
            }
        }
    }
    const dim3 grid(
        static_cast<unsigned>(args.tokens),
        static_cast<unsigned>((args.hidden / 8 + kCombineThreads - 1) / kCombineThreads));
    if (args.pdl != 0) {
        CUDA_CHECK(pdl::launch_dependent({grid, dim3(kCombineThreads), 0, stream},
                                         combine_kernel<K>, args));
        return;
    }
    combine_kernel<K><<<grid, kCombineThreads, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

// Read the slot map up front and expose all expert packets before
// consuming the first rank. Each thread owns consecutive BF16 pairs.
template <int K>
__global__ __launch_bounds__(kCombineThreads) void combine_window_kernel(CombineArgs a) {
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    constexpr int Pairs = 2, width = Pairs * 2;
    using Packet = uint2;
    const int t  = blockIdx.y;
    const int h  = (static_cast<int>(blockIdx.x) * kCombineThreads + threadIdx.x) * width;
    if (h >= a.hidden) return;
    const auto offset = static_cast<std::int64_t>(t) * a.hidden + h;
    const auto base   = static_cast<std::int64_t>(t) * K;
    int slot[K];
    float weight[K];
#pragma unroll
    for (int i = 0; i < K; ++i) {
        slot[i]   = a.slot_of[base + i];
        weight[i] = a.weights[base + i];
    }
    const auto* y = static_cast<const __nv_bfloat16*>(a.y);
    auto* out     = static_cast<__nv_bfloat16*>(a.out) + offset;
    Packet shared{}, residual{};
    if (a.shared)
        shared =
            *reinterpret_cast<const Packet*>(static_cast<const __nv_bfloat16*>(a.shared) + offset);
    if (a.add_residual) residual = *reinterpret_cast<const Packet*>(out);
    const float logit =
        a.shared_gate ? __bfloat162float(static_cast<const __nv_bfloat16*>(a.shared_gate)[t]) : 0.f;
    Packet raw[K];
#pragma unroll
    for (int i = 0; i < K; ++i)
        raw[i] =
            *reinterpret_cast<const Packet*>(y + static_cast<std::int64_t>(slot[i]) * a.hidden + h);
    const float gate  = a.shared_gate ? 1.f / (1.f + expf(-logit)) : 1.f;
    float2 sum[Pairs] = {};
    const auto read   = [](const Packet& p, int j) {
        return __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&p)[j]);
    };
#pragma unroll
    for (int i = 0; i < K; ++i) {
#pragma unroll
        for (int j = 0; j < Pairs; ++j) {
            const auto v = read(raw[i], j);
            sum[j].x     = fmaf(weight[i], v.x, sum[j].x);
            sum[j].y     = fmaf(weight[i], v.y, sum[j].y);
        }
    }
    Packet result;
#pragma unroll
    for (int j = 0; j < Pairs; ++j) {
        if (a.shared) {
            const auto v = read(shared, j);
            sum[j].x     = fmaf(gate, v.x, sum[j].x);
            sum[j].y     = fmaf(gate, v.y, sum[j].y);
        }
        if (a.add_residual) {
            const auto v = read(residual, j);
            sum[j].x += v.x;
            sum[j].y += v.y;
        }
        reinterpret_cast<__nv_bfloat162*>(&result)[j] = __floats2bfloat162_rn(sum[j].x, sum[j].y);
    }
    *reinterpret_cast<Packet*>(out) = result;
}

// At full fan-in the wide gather holds 8 x 16 bytes of Y per thread.
// On small grids, give each lane just one pair. This cuts the live Y to
// 32 bytes and exposes up to four times as many CTAs. Visit adjacent runs
// of one token together and ask for its metadata before optional inputs.
__global__ void combine_pairs_kernel(CombineArgs a) {
    // CombineArgs::pdl: y comes from the down stage.
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int t = static_cast<int>(blockIdx.y);
    const int h =
        (static_cast<int>(blockIdx.x) * kCombineThreads + static_cast<int>(threadIdx.x)) * 2;
    const auto* y = static_cast<const __nv_bfloat16*>(a.y);
    int slot[kCombineBatch];
    float weight[kCombineBatch];
#pragma unroll
    for (int i = 0; i < kCombineBatch; ++i) {
        slot[i]   = a.slot_of[t * kCombineBatch + i];
        weight[i] = a.weights[t * kCombineBatch + i];
    }
    if (h >= a.hidden) return;
    const auto offset = static_cast<std::int64_t>(t) * a.hidden + h;
    auto* out = reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(a.out) + offset);
    __nv_bfloat162 shared{}, residual{};
    if (a.shared != nullptr) {
        shared = *reinterpret_cast<const __nv_bfloat162*>(
            static_cast<const __nv_bfloat16*>(a.shared) + offset);
    }
    if (a.add_residual) residual = *out;
    float gate = 1.0F;
    if (a.shared_gate != nullptr) {
        const float l = __bfloat162float(static_cast<const __nv_bfloat16*>(a.shared_gate)[t]);
        gate          = 1.0F / (1.0F + expf(-l));
    }
    __nv_bfloat162 raw[kCombineBatch];
#pragma unroll
    for (int i = 0; i < kCombineBatch; ++i) {
        raw[i] = *reinterpret_cast<const __nv_bfloat162*>(
            y + static_cast<std::int64_t>(slot[i]) * a.hidden + h);
    }
    float2 sum{};
#pragma unroll
    for (int i = 0; i < kCombineBatch; ++i) {
        const auto v = __bfloat1622float2(raw[i]);
        sum.x        = fmaf(weight[i], v.x, sum.x);
        sum.y        = fmaf(weight[i], v.y, sum.y);
    }
    if (a.shared != nullptr) {
        const auto v = __bfloat1622float2(shared);
        sum.x        = fmaf(gate, v.x, sum.x);
        sum.y        = fmaf(gate, v.y, sum.y);
    }
    if (a.add_residual) {
        const auto v = __bfloat1622float2(residual);
        sum.x += v.x;
        sum.y += v.y;
    }
    *out = __floats2bfloat162_rn(sum.x, sum.y);
}

} // namespace

void launch_select(const SelectArgs& args, cudaStream_t stream) {
    if (args.experts > 256 && args.experts <= kWideExperts && args.top_k >= 8 &&
        args.tokens > kPlanWarps && args.tokens <= (kSelectWarps / 4) * device_class().sms) {
        const unsigned blocks =
            static_cast<unsigned>((args.tokens + kEightWarps - 1) / kEightWarps);
        select_score_kernel<<<blocks, kEightWarps * 32, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (args.tokens > kPlanWarps && args.top_k == 8 &&
        (args.experts == 128 || args.experts == 256)) {
        const unsigned blocks =
            static_cast<unsigned>((args.tokens + kEightWarps - 1) / kEightWarps);
        const bool plain = !args.sigmoid && !args.selection_bias && !args.expert_scale;
        const auto kernel =
            args.experts == 128
                ? (plain ? select_eight_kernel<4, true> : select_eight_kernel<4, false>)
                : (plain ? select_eight_kernel<8, true> : select_eight_kernel<8, false>);
        kernel<<<blocks, kEightWarps * 32, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const unsigned blocks = static_cast<unsigned>((args.tokens + kSelectWarps - 1) / kSelectWarps);
    const auto kernel     = args.experts <= 64    ? select_kernel<2>
                            : args.experts <= 128 ? select_kernel<4>
                            : args.experts <= 256 ? select_kernel<8>
                            : args.experts <= 512 ? select_kernel<16>
                                                  : select_kernel<kPerLane>;
    kernel<<<blocks, kSelectWarps * 32, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

// Plan counters: (kPlanWarps + 2) ints per expert. NINFERNO-SPECIAL(arch:sm75): kMaxExperts of them
// take 72 KiB, over Turing's 64 KiB; the kernels ask for what the build holds, and a call for what
// its own experts need (910 on Turing, more than any MoE served).
constexpr std::size_t kPlanSharedCeiling =
    std::min(sizeof(int) * (kPlanWarps + 2) * kMaxExperts, kMaxSharedBytesPerBlock);

std::size_t plan_shared_bytes(int experts) {
    const std::size_t bytes = sizeof(int) * static_cast<std::size_t>(kPlanWarps + 2) * experts;
    if (bytes > kPlanSharedCeiling) {
        throw std::invalid_argument("moe: " + std::to_string(experts) +
                                    " experts exceed this build's plan shared memory");
    }
    return bytes;
}

} // namespace

void launch_plan(const PlanArgs& args, cudaStream_t stream) {
    const std::size_t smem = plan_shared_bytes(args.experts);
    if (vote_plan_fits(args)) return launch_vote_plan(args, stream);
    // Long resident prompts can reuse disjoint pieces of slot_of.
    // Preserve the general job loop for non-power-of-two widths.
    const int width = args.job_columns;
    if (args.experts <= 512 && args.assignments >= 131072 && args.assignments <= 524288 &&
        (width == 8 || width == 16 || width == 32 || width == 64)) {
        if (args.assignments <= 262144) return launch_tiled_plan<4096>(args, stream);
        return launch_tiled_plan<8192>(args, stream);
    }
    // At least eight independent windows. Double the warp count once the
    // grid would require another round, where the expert counters still
    // fit without opting into extra shared memory.
    constexpr int lanes = 32 * (kPlanWarps / 2);
    if (args.experts == 256 && args.top_k == 8 && args.assignments > 32768 &&
        args.assignments < 131072 &&
        (args.job_columns == 8 || args.job_columns == 16 || args.job_columns == 32 ||
         args.job_columns == 64))
        return launch_compact_tiles(args, stream);

    if (args.assignments >= 8 * lanes && args.assignments <= std::numeric_limits<int>::max() / 2 &&
        args.experts <= 2 * lanes) {
        if (vote_window_fits(args)) return launch_vote_window(args, stream);
        if (args.experts <= lanes && args.assignments >= kMaxWindows * lanes)
            return launch_windows<2 * kPlanWarps>(args, stream);
        return launch_windows<kPlanWarps>(args, stream);
    }
    static ::ninferno::PerDevice<bool> attribute;
    // Eight full warps of experts amortize the cross-warp scan. Smaller plans
    // fit the default shared-memory limit and retain the one-warp scan.
    if (args.experts >= 256) {
        ::ninferno::allow_dynamic_smem(attribute, plan_kernel<true>,
                                       static_cast<int>(kPlanSharedCeiling));
        plan_kernel<true><<<1, kPlanWarps * 32, smem, stream>>>(args);
    } else {
        plan_kernel<false><<<1, kPlanWarps * 32, smem, stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
}

bool try_packed_plan(const SelectArgs& select, const PlanArgs& plan, const GemmArgs& a,
                     cudaStream_t stream, bool pdl) {
    if (a.xq == nullptr || !select.sigmoid || select.tokens > kPlanWarps || select.experts <= 256 ||
        select.experts > kWideExperts || plan.assignments > kPlanShortWarps * 32) {
        return false;
    }

    const ProjectedPack q{static_cast<const __nv_bfloat16*>(a.xq),
                          a.xq_codes,
                          a.xq_scales,
                          a.xq_sums,
                          a.xq_ldx,
                          a.xq_k,
                          a.xq_ld,
                          a.xq_lanes,
                          a.xq_group};
    constexpr int per_lane = 4;
    const bool share       = select.tokens * kWideExperts <= per_lane * kPlanWarps * 32;
    const bool narrow      = !share && select.tokens <= kSelectWarps;
    const auto kernel      = share    ? packed_plan<kPlanWarps, kPlanWarps>
                             : narrow ? packed_plan<kSelectWarps, 0>
                                      : packed_plan<kPlanWarps, 0>;
    const unsigned threads = 32 * (narrow ? kSelectWarps : kPlanWarps);
    const auto tasks       = static_cast<std::int64_t>(select.tokens) * (q.ld / 32);
    const auto blocks      = 1 + static_cast<unsigned>((tasks + threads - 1) / threads);
    CUDA_CHECK(pdl::launch({dim3(blocks), dim3(threads), wide_shared_bytes(select.tokens), stream},
                           pdl, true, kernel, select, plan, static_cast<const __nv_bfloat16*>(a.x),
                           q));
    return true;
}

bool try_projected_plan(const SelectArgs& select, const PlanArgs& plan, const void* input,
                        cudaStream_t stream, bool pdl) {
    if (!select.sigmoid || select.tokens > kPlanWarps || select.experts <= 256 ||
        select.experts > kWideExperts || plan.assignments > kPlanShortWarps * 32) {
        return false;
    }
    using Row              = const __nv_bfloat16*;
    constexpr int per_lane = 4;
    const bool share       = select.tokens * kWideExperts <= per_lane * kPlanWarps * 32;
    const bool narrow      = !share && select.tokens <= kSelectWarps;
    const auto kernel      = share    ? select_plan_wide_kernel<kPlanWarps, true, kPlanWarps, Row>
                             : narrow ? select_plan_wide_kernel<kSelectWarps, true, 0, Row>
                                      : select_plan_wide_kernel<kPlanWarps, true, 0, Row>;
    const unsigned threads = 32 * (narrow ? kSelectWarps : kPlanWarps);
    CUDA_CHECK(pdl::launch({dim3(1), dim3(threads), wide_shared_bytes(select.tokens), stream}, pdl,
                           true, kernel, select, plan, static_cast<Row>(input)));
    return true;
}

namespace {

// Four tokens per CTA. The router already rounded each logit to
// BF16. Read that row directly, independently of sibling CTAs
// packing expert activations. One launch covers both consumers.
__global__ __launch_bounds__(128) void projected_slice(SelectArgs a, GemmArgs g, int slices) {
    pdl::wait_for_dependencies();
    if (blockIdx.x < static_cast<unsigned>(slices)) {
        const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
        const int t        = blockIdx.x * 4 + warp;
        const auto* values = static_cast<const __nv_bfloat16*>(g.x);
        if (t >= a.tokens) return;
        select_token_lanes<16, true>(ProjectedRow{a, values}, t, lane);
        return;
    }
    const auto task = static_cast<std::int64_t>(blockIdx.x - slices) * blockDim.x + threadIdx.x;
    if (task < static_cast<std::int64_t>(a.tokens) * (g.xq_ld / 32)) {
        quantize_x_task(static_cast<const __nv_bfloat16*>(g.xq), g.xq_ldx, g.xq_k, g.xq_ld, task,
                        g.xq_codes, g.xq_scales, g.xq_sums, g.xq_lanes, g.xq_group);
    }
}

} // namespace

bool try_projected_selection(const SelectArgs& s, const GemmArgs& a, cudaStream_t stream) {
    if (!s.sigmoid || s.experts <= 256 || s.experts > kWideExperts || s.top_k < 8 || s.top_k > 16 ||
        s.tokens <= kPlanWarps || s.tokens > 2048)
        return false;
    const int slices         = (s.tokens + 3) / 4;
    const std::int64_t tasks = a.xq ? static_cast<std::int64_t>(a.tokens) * (a.xq_ld / 32) : 0;
    const auto blocks        = static_cast<unsigned>(slices + (tasks + 127) / 128);
    CUDA_CHECK(pdl::launch({dim3(blocks), dim3(128), 0, stream}, a.pdl != 0, true, projected_slice,
                           s, a, slices));
    return true;
}

void launch_select_plan(const SelectArgs& select, const PlanArgs& plan, cudaStream_t stream,
                        bool pdl) {
    if (select.tokens > kPlanWarps) {
        throw std::invalid_argument("moe: a fused selection and plan covers at most 16 tokens");
    }
    // Urgent, as the router: one CTA on the path that sets the layer's length, which beside the
    // shared expert's grids on the branch stream waited for an SM (RTX 5090, Nemotron 3.5 C=1
    // decode: 11 us beside them).
    if (short_route(select.experts, select.top_k)) {
        if (select.experts <= 128) {
            launch_route_short<4>(select, plan, stream, pdl);
        } else {
            launch_route_short<8>(select, plan, stream, pdl);
        }
        return;
    }
    if (select.experts > 256 && select.experts <= kWideExperts &&
        plan.assignments <= kPlanShortWarps * 32) {
        const bool small = select.tokens <= kSelectWarps;
#ifdef NINFERNO_BUILD_ARCH_SPECIFIC
        // A full SM12x build reduces register use with staged scores (75 to 64).
        // SM86/89 instead used 120 to 122 registers, with losses above four tokens.
        if (!select.sigmoid && small) {
            // Use the largest power of two warps that fits per token.
            const auto kernel =
                select.tokens <= 1   ? select_plan_wide_kernel<kSelectWarps, false, 8>
                : select.tokens <= 2 ? select_plan_wide_kernel<kSelectWarps, false, 4>
                : select.tokens <= 4 ? select_plan_wide_kernel<kSelectWarps, false, 2>
                                     : select_plan_wide_kernel<kSelectWarps, false, 1>;
            CUDA_CHECK(pdl::launch(
                {dim3(1), dim3(kSelectWarps * 32), wide_shared_bytes(select.tokens), stream}, false,
                true, kernel, select, plan));
            return;
        }
#endif
        const auto kernel = select.sigmoid ? (small ? select_plan_wide_kernel<kSelectWarps, true>
                                                    : select_plan_wide_kernel<kPlanWarps, true>)
                                           : (small ? select_plan_wide_kernel<kSelectWarps>
                                                    : select_plan_wide_kernel<kPlanWarps>);
        const unsigned threads = 32 * (small ? kSelectWarps : kPlanWarps);
        CUDA_CHECK(pdl::launch({dim3(1), dim3(threads), wide_shared_bytes(select.tokens), stream},
                               false, true, kernel, select, plan));
        return;
    }
    const std::size_t smem =
        std::max(plan_shared_bytes(plan.experts), std::size_t{48 * kPlanShortWarps * sizeof(int)});
    static ::ninferno::PerDevice<bool> attribute;
    ::ninferno::allow_dynamic_smem(attribute, select_plan_kernel, static_cast<int>(kPlanSharedCeiling));
    CUDA_CHECK(pdl::launch({dim3(1), dim3(kPlanWarps * 32), smem, stream}, false, true,
                           select_plan_kernel, select, plan));
}

namespace {
// After the short routes, an eight-rank or wider gather can
// still be latency limited. Four of the original two-warp CTAs
// per SM issue only eight warps of dependent loads. Through this
// point use four features per lane to expose more independent
// packets. Beyond it keep the eight-feature bandwidth path.
bool use_medium_window(const CombineArgs& a, std::int64_t wide_ctas) {
    return a.top_k >= 8 && a.top_k <= 16 && a.tokens > 4 && a.hidden % 8 == 0 &&
           wide_ctas <= 4LL * device_class().sms;
}
} // namespace

void launch_combine(const CombineArgs& args, cudaStream_t stream) {
    // Once the original grid exposes enough parallelism, its wider loads
    // are cheaper than four sets of metadata loads. See proposal AY.
    constexpr int max_wide_ctas = 96;
    const int wide_runs         = (args.hidden / 8 + kCombineThreads - 1) / kCombineThreads;
    if (args.top_k == kCombineBatch &&
        static_cast<std::int64_t>(args.tokens) * wide_runs <= max_wide_ctas) {
        const dim3 grid(
            static_cast<unsigned>((args.hidden / 2 + kCombineThreads - 1) / kCombineThreads),
            static_cast<unsigned>(args.tokens));
        if (args.pdl != 0) {
            CUDA_CHECK(pdl::launch_dependent({grid, dim3(kCombineThreads), 0, stream},
                                             combine_pairs_kernel, args));
        } else {
            combine_pairs_kernel<<<grid, kCombineThreads, 0, stream>>>(args);
            CUDA_CHECK(cudaGetLastError());
        }
        return;
    }
    const auto wide_ctas    = static_cast<std::int64_t>(args.tokens) * wide_runs;
    const bool short_window = args.top_k >= 1 && args.top_k <= 16 && args.top_k != 8 &&
                              (args.top_k < 8 || args.tokens > 4) && args.hidden % 8 == 0 &&
                              wide_ctas <= max_wide_ctas;
    if (short_window || (wide_ctas > max_wide_ctas && use_medium_window(args, wide_ctas))) {
        static const auto window = std::array{
            combine_window_kernel<1>,  combine_window_kernel<2>,  combine_window_kernel<3>,
            combine_window_kernel<4>,  combine_window_kernel<5>,  combine_window_kernel<6>,
            combine_window_kernel<7>,  combine_window_kernel<8>,  combine_window_kernel<9>,
            combine_window_kernel<10>, combine_window_kernel<11>, combine_window_kernel<12>,
            combine_window_kernel<13>, combine_window_kernel<14>, combine_window_kernel<15>,
            combine_window_kernel<16>};
        const dim3 grid((args.hidden / 4 + kCombineThreads - 1) / kCombineThreads, args.tokens);
        CUDA_CHECK(pdl::launch({grid, dim3(kCombineThreads), 0, stream}, args.pdl != 0, false,
                               window[args.top_k - 1], args));
        return;
    }
    switch (args.top_k) {
    case 2:
        return launch_combine_k<2>(args, stream);
    case 4:
        return launch_combine_k<4>(args, stream);
    default:
        return launch_combine_k<0>(args, stream);
    }
}

} // namespace ninferno::ops::detail::moe
