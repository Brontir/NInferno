// The expert offload's miss staging (MoeWeights::staging): before the expert stages of a call of
// any width, every routed expert whose table entry lies outside the
// VRAM arena [arena_begin, arena_end) has its planes copied into a staging slot, at a copy
// kernel's full PCIe rate (the expert kernels reading mapped host memory in place reach about
// two thirds of it: RTX 3090, Qwen4 IQ3_XXS, 14 against 22 GB/s). The call's own tables then
// point each routed expert at its staging slot or, when it is held, where the cache holds it; the
// expert stages read those. The bytes are the same, so is the result.
#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/host_moe/expert_fetch.h"
#include "ops/host_moe/host_moe.h"
#include "ops/moe/moe_internal.h"

#include <cuda_bf16.h>

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace ninferno::ops::detail::moe {
namespace {

constexpr int kStageThreads = 256;

// One part is the whole-slot protocol. Divide before multiplying so
// that even a pathologically large stride cannot overflow the budget.
__host__ __device__ constexpr int fetch_parts(std::size_t stride, int misses) {
    if (misses <= 0 || stride < 2 * host_moe::kFetchRange) return 1;
    const auto ranges = (stride - 1) / host_moe::kFetchRange + 1;
    return ranges <= static_cast<std::size_t>(host_moe::kFetchTickets / misses)
               ? static_cast<int>(ranges)
               : 1;
}

static_assert(fetch_parts(2 * host_moe::kFetchRange, 0) == 1);
static_assert(fetch_parts(2 * host_moe::kFetchRange - 16, 1) == 1);
static_assert(fetch_parts(2 * host_moe::kFetchRange, host_moe::kMaxFetches) == 2);
static_assert(fetch_parts(2 * host_moe::kFetchRange + 16, host_moe::kMaxFetches) == 1);
static_assert(fetch_parts(3 * host_moe::kFetchRange, host_moe::kFetchTickets / 3) == 3);
static_assert(fetch_parts(3 * host_moe::kFetchRange, host_moe::kFetchTickets / 3 + 1) == 1);
static_assert(fetch_parts(static_cast<std::size_t>(-1), 1) == 1);

// The copies a call's plan hands the copy kernel (StageArgs::plan, device scratch).
struct StagePlan {
    int count;
    int parts;
    int pad[2];
    const std::uint8_t* src[kStageMaxExperts][kExpertPlanes];
    std::uint8_t* dst[kStageMaxExperts];
};

static_assert(sizeof(StagePlan) <= kStagePlanBytes);

__device__ const std::uint8_t* bank_plane(const StageArgs& a, int q, int e) {
    return a.cache.slots > 0
               ? (a.cache.plane[q] != 0 && a.cache.bank[q] != nullptr
                      ? a.cache.bank[q] + static_cast<std::size_t>(e) * a.cache.plane[q]
                      : nullptr)
               : a.tables[q / 3][(q % 3) * a.experts + e];
}

struct PackedJobs {
    const int* ids;
    const int* rows;
    const int* count;
};

__global__ __launch_bounds__(512) void plan_from_jobs(StageArgs a, PackedJobs jobs) {
    pdl::trigger_dependents();
    __shared__ int score[512];
    const int tid = threadIdx.x;
    score[tid]    = 0;
    pdl::wait_for_dependencies();
    const int count = *jobs.count;
    __syncthreads();
#pragma unroll 4
    for (int j = tid; j < count; j += 512) atomicAdd(&score[jobs.ids[j]], jobs.rows[j]);
    __syncthreads();
    const int own    = score[tid];
    const auto* code = own ? a.tables[0][tid] : nullptr;
    const bool miss  = own && !(code >= a.arena_begin && code < a.arena_end);
    // A positive priority unique to each missed expert, larger first.
    // The host caps the assignment count so the shift fits a signed int.
    score[tid]        = miss ? (own << 10) + (1023 - tid) : 0;
    const int touched = __syncthreads_count(own > 0);
    const int missing = __syncthreads_count(miss);
    auto* plan        = static_cast<StagePlan*>(a.plan);
    if (!tid) {
        plan->count = min(missing, a.staging_slots);
        if (a.stats) {
            auto* s = a.stats + (a.admits ? 0 : 4);
            ++s[0];
            s[1] += touched;
            s[2] += missing;
        }
    }
    const int lane = tid % 4;
    __shared__ int ranks[512];
    if (missing) {
        for (int base = 0; base < a.experts; base += 512 / 4) {
            const int e   = base + tid / 4;
            const int key = e < a.experts ? score[e] : 0;
            int rank      = 0;
#pragma unroll 8
            for (int j = lane; j < a.experts; j += 4) rank += score[j] > key;
#pragma unroll
            for (int d = 4 / 2; d; d /= 2) rank += __shfl_xor_sync(0xffffffffu, rank, d);
            if (e < a.experts && !lane) ranks[e] = rank;
        }
        __syncthreads();
    }
    // All ranks are visible before inactive experts can exit.
    if (!own) return;
    const int rank  = miss ? ranks[tid] : a.staging_slots;
    const bool copy = rank < a.staging_slots;
    auto* dst       = copy ? a.staging + static_cast<std::size_t>(rank) * a.slot_bytes : nullptr;
    if (copy) plan->dst[rank] = dst;
#pragma unroll
    for (int q = 0; q < kExpertPlanes; q++) {
        if (q >= a.planes) continue;
        const int row   = q % 3 * a.experts + tid;
        const auto* ptr = a.tables[q / 3][row];
        if (copy) {
            const auto* src    = bank_plane(a, q, tid);
            plan->src[rank][q] = src;
            ptr                = src ? dst + a.at[q] : nullptr;
        }
        a.out[q / 3][row] = ptr;
    }
}

// Inclusive stable prefix of per-thread expert counts. The eight warp totals are
// read only after the exchange and remain live until each plan has finished using them.
__device__ __forceinline__ int stage_prefix(int count, int* totals) {
    constexpr unsigned mask = 0xffffffffu;
    const int lane          = threadIdx.x & 31;
    const int warp          = threadIdx.x >> 5;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        const int earlier = __shfl_up_sync(mask, count, delta);
        if (lane >= delta) { count += earlier; }
    }
    if (lane == 31) { totals[warp] = count; }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < kStageThreads / 32; ++w) {
        if (w < warp) { count += totals[w]; }
    }
    return count;
}

// An independent prompt does not evict residents. Give each expert
// one thread and replace the quadratic priority comparison with a
// histogram. One warp contributes at most 32 votes to its own byte.
template <int Threads>
__global__ __launch_bounds__(Threads) void frequency_plan(StageArgs a) {
    static_assert(Threads == 512 || Threads == 1024);
    constexpr int high = 127, groups = Threads / 128;
    __shared__ int rows[Threads], prefix[128], totals[4];
    __shared__ unsigned histogram[groups][128];
    // Each saturated expert consumes at least 127 of at most
    // 64*Threads assignments. They are the only ones which must
    // compare full counts to one another.
    __shared__ int hot[64 * Threads / high], nhot;
    pdl::trigger_dependents();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    rows[tid]                       = 0;
    histogram[tid / 128][tid % 128] = 0;
    if (!tid) nhot = 0;
    pdl::wait_for_dependencies();
    __syncthreads();
    for (int i = tid; i < a.assignments; i += Threads) atomicAdd(rows + a.ids[i], 1);
    __syncthreads();
    const int n       = rows[tid];
    const int touched = __syncthreads_count(n != 0);
    const auto* p     = n ? a.tables[0][tid] : nullptr;
    const bool miss   = n && !(p >= a.arena_begin && p < a.arena_end);
    const int misses  = __syncthreads_count(miss);
    auto* plan        = static_cast<StagePlan*>(a.plan);
    if (!tid) {
        plan->count = min(misses, a.staging_slots);
        if (a.stats) {
            auto* s = a.stats + (a.admits ? 0 : 4);
            ++s[0];
            s[1] += touched;
            s[2] += misses;
        }
    }
    if (touched < kStageThreads / 2) {
        // Below the existing plane-parallel crossover, gather
        // live IDs by warp. Their order does not matter here.
        // Ties are settled by expert ID during the subgroup rank.
        rows[tid]       = miss ? n : misses ? 0 : a.staging_slots;
        unsigned active = __ballot_sync(0xffffffffu, n > 0);
        const int base  = __shfl_sync(0xffffffffu, lane ? 0 : atomicAdd(&nhot, __popc(active)), 0);
        if (n) hot[base + __popc(active & ((1u << lane) - 1u))] = tid;
        __syncthreads();
        // A fully resident list only needs its table gather.
        if (misses) {
            const int j = tid / 4;
            const int e = j < touched ? hot[j] : 0;
            const int c = j < touched ? rows[e] : 0;
            int rank    = 0;
#pragma unroll 4
            for (int i = tid % 4; i < touched; i += 4) {
                const int next = hot[i];
                rank += rows[next] > c || (rows[next] == c && next < e);
            }
            rank += __shfl_xor_sync(0xffffffffu, rank, 1);
            rank += __shfl_xor_sync(0xffffffffu, rank, 2);
            // All comparisons read the old counts before scratch reuse.
            __syncthreads();
            if (tid % 4 == 0 && j < touched) rows[e] = c ? rank : a.staging_slots;
            __syncthreads();
        }
        for (int i = tid; i < touched * a.planes; i += Threads) {
            const int expert = hot[i / a.planes], q = i % a.planes;
            const int at      = (q % 3) * a.experts + expert;
            const auto* entry = a.tables[q / 3][at];
            const int k       = rows[expert];
            if (k < a.staging_slots) {
                auto* slot      = a.staging + static_cast<std::size_t>(k) * a.slot_bytes;
                const auto* src = bank_plane(a, q, expert);
                plan->src[k][q] = src;
                if (q == 0) plan->dst[k] = slot;
                entry = src ? slot + a.at[q] : nullptr;
            }
            a.out[q / 3][at] = entry;
        }
        return;
    }
    const int score     = miss ? min(n, high) : 0;
    const unsigned same = __match_any_sync(0xffffffffu, score);
    const int lower     = __popc(same & ((1u << lane) - 1u));
    if (score == high) hot[atomicAdd(&nhot, 1)] = tid;
    if (miss && !lower)
        atomicAdd(&histogram[warp / 4][score], unsigned(__popc(same)) << (8 * (warp % 4)));
    __syncthreads();
    // Exclusive offsets in descending frequency order. The
    // unsigned dot sums four independent warp counts at once.
    unsigned before = 0;
    if (tid < 128) {
        unsigned amount = 0;
#pragma unroll
        for (int i = 0; i < groups; ++i)
            amount = __dp4a(histogram[i][high - tid], 0x01010101u, amount);
        unsigned sum = amount;
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            unsigned prev = __shfl_up_sync(0xffffffffu, sum, d);
            if (lane >= d) sum += prev;
        }
        if (lane == 31) totals[warp] = sum;
        before = sum - amount;
    }
    __syncthreads();
    if (tid < 128) {
#pragma unroll
        for (int w = 0; w < 3; ++w)
            if (w < warp) before += totals[w];
        prefix[high - tid] = before;
    }
    __syncthreads();
    if (!n) return;
    int rank = a.staging_slots;
    if (score == high) {
        rank = 0;
#pragma unroll 4
        for (int i = 0; i < nhot; ++i) {
            const int e = hot[i];
            rank += rows[e] > n || (rows[e] == n && e < tid);
        }
    } else if (miss) {
        // Earlier warps and earlier lanes resolve ties by expert ID.
        unsigned prior = lower;
#pragma unroll
        for (int i = 0; i < groups; ++i) {
            const unsigned v = histogram[i][score];
            if (i < warp / 4) prior = __dp4a(v, 0x01010101u, prior);
            if (i == warp / 4)
                prior = __dp4a(v & ((1u << (8 * (warp % 4))) - 1u), 0x01010101u, prior);
        }
        rank = prefix[score] + prior;
    }
    const bool copy = rank < a.staging_slots;
    auto* slot      = copy ? a.staging + static_cast<std::size_t>(rank) * a.slot_bytes : nullptr;
    if (copy) plan->dst[rank] = slot;
#pragma unroll
    for (int q = 0; q < kExpertPlanes; q++) {
        if (q >= a.planes) continue;
        const int at      = (q % 3) * a.experts + tid;
        const auto* entry = a.tables[q / 3][at];
        if (copy) {
            const auto* src    = bank_plane(a, q, tid);
            plan->src[rank][q] = src;
            entry              = src ? slot + a.at[q] : nullptr;
        }
        a.out[q / 3][at] = entry;
    }
}

// What being routed by the cache's next call adds to an expert's heat: twice as much every
// kExpertHeatHalf assignments, for the heats of all to fall by half against it.
__device__ __forceinline__ float call_heat(const MoeDeviceCache& c) {
    return exp2f(static_cast<float>(*c.routed) / kExpertHeatHalf);
}

// The end of an admitting call: its assignments are counted, and before a call's heat leaves a
// float's range the heats are scaled down to begin again at one. Every thread of the CTA, after the
// call's heats are written and it has read the count.
__device__ __forceinline__ void count_call(const StageArgs& a, float heat) {
    constexpr float kMost = 0x1p32F;
    const bool scale      = 2 * heat > kMost;
    if (scale) {
        __syncthreads();
        for (int e = threadIdx.x; e < a.experts; e += kStageThreads) { a.cache.heat[e] /= heat; }
    }
    if (threadIdx.x == 0) { *a.cache.routed = a.assignments + (scale ? 0 : *a.cache.routed); }
}

// Only the first missing-count candidates in a 64-slot stripe
// can reach the global answer. Keep them already in tie order,
// which makes stripe order sufficient for equal heat across stripes.
__device__ __forceinline__ void stripe_cold(const int* heat, int slots, int quota, short* cold,
                                            int& count, int* scan) {
    constexpr int stripe = 64;
    static_assert(kStageMaxExperts <= 16 * stripe && kStageMaxExperts % stripe == 0);
    const int tid     = threadIdx.x;
    const int width   = ((slots + stripe - 1) / stripe) * quota;
    const float taken = CUDART_INF_F;
    if (tid < width) cold[tid] = -1;
    __syncthreads();
    int mine = 0;
    for (int sl = tid; sl < slots; sl += kStageThreads) {
        const int base  = sl & ~(stripe - 1);
        const float own = __int_as_float(heat[sl]);
        if (own == taken) continue;
        ++mine;
        int rank = 0;
#pragma unroll
        for (int i = 0; i < stripe; ++i) {
            const float other = __int_as_float(heat[base + i]);
            rank += other < own || (other == own && base + i < sl);
        }
        if (rank < quota) cold[(sl / stripe) * quota + rank] = static_cast<short>(sl);
    }
    const int free = stage_prefix(mine, scan);
    if (tid == kStageThreads - 1) count = free;
    const int sl = tid < width ? cold[tid] : -1;
    int rank     = 0;
    if (sl >= 0) {
        const float own = __int_as_float(heat[sl]);
#pragma unroll 8
        for (int i = 0; i < width; ++i) {
            const int s       = cold[i];
            const float other = s >= 0 ? __int_as_float(heat[s]) : taken;
            rank += other < own || (other == own && i < tid);
        }
    }
    __syncthreads();
    if (sl >= 0 && rank < quota) cold[rank] = static_cast<short>(sl);
}

// A call of few assignments whose experts the cache holds, every one: nothing to place, nothing to
// copy. A thread an assignment reads its expert's entries, all planes at once, and the CTA agrees;
// an expert routed twice has two threads that write the same words. False, with nothing written,
// where one is missed. `first`: whether the thread is the first to count its expert.
__device__ __forceinline__ bool stage_held(const StageArgs& a, bool first) {
    const int tid    = static_cast<int>(threadIdx.x);
    const bool takes = tid < a.assignments;
    const int e      = takes ? a.ids[tid] : 0;
    const std::uint8_t* entry[kExpertPlanes];
#pragma unroll
    for (int q = 0; q < kExpertPlanes; ++q) {
        entry[q] = takes && q < a.planes ? a.tables[q / 3][(q % 3) * a.experts + e] : nullptr;
    }
    // A prefetch asks for experts no call has routed yet: it heats none.
    const bool routed = a.out[0] != nullptr;
    const float heat  = routed ? call_heat(a.cache) : 0.0F;
    const float own   = first && routed ? a.cache.heat[e] : 0.0F;
    const bool missed = takes && !(entry[0] >= a.arena_begin && entry[0] < a.arena_end);
    if (__syncthreads_or(missed) != 0) return false;
    if (first && routed) { a.cache.heat[e] = own + heat; }
    if (takes) {
#pragma unroll
        for (int q = 0; q < kExpertPlanes; ++q) {
            if (q < a.planes && a.out[q / 3] != nullptr) {
                a.out[q / 3][(q % 3) * a.experts + e] = entry[q];
            }
        }
    }
    if (routed) { count_call(a, heat); }
    if (a.stats != nullptr) {
        const int experts = __syncthreads_count(first);
        if (tid == 0) {
            a.stats[0] += 1;
            a.stats[1] += static_cast<unsigned long long>(experts);
        }
    }
    if (tid == 0) {
        static_cast<StagePlan*>(a.plan)->count = 0;
        if (a.mailbox != nullptr) a.state[1] = 0;
    }
    return true;
}

__device__ __forceinline__ void publish_fetch(const StageArgs& a, StagePlan* plan, int tid) {
    __syncthreads();
    if (tid == 0) {
        auto* box   = static_cast<host_moe::FetchBox*>(a.fetch);
        const int m = plan->count;
        if (m > 0) {
            const int parts = fetch_parts(a.slot_bytes, m);
            box->layer      = a.layer;
            box->count      = m;
            box->parts      = parts;
            unsigned seq    = a.fetch_state[0] + 1;
            if (seq == 0) {
                // Zero means no fetch. Discard old, potentially dormant
                // ticket stamps before reusing a sequence number.
                for (int i = 0; i < host_moe::kFetchTickets; ++i) box->ready[i].seq = 0;
                seq = 1;
            }
            __threadfence_system();
            a.fetch_state[0] = seq;
            a.fetch_state[1] = seq;
            box->seq         = seq;
            __threadfence_system();
            // Mailboxes with only a done-word responder keep that protocol.
            plan->parts = parts > 1 && box->progressive ? parts : 1;
        } else {
            a.fetch_state[1] = 0;
        }
    }
}

// Preserve the precise file-request order. Keep the compact rows in
// dead copy-plan storage only until the request kernel reads them.
__global__ __launch_bounds__(256) void file_routes(StageArgs a) {
    pdl::trigger_dependents();
    __shared__ int hist[512];
    const int tid = threadIdx.x;
    hist[tid] = hist[tid + 256] = 0;
    pdl::wait_for_dependencies();
    __syncthreads();
#pragma unroll 4
    for (int i = blockIdx.x * 256 + tid; i < a.assignments; i += 32 * 256)
        atomicAdd(&hist[a.ids[i]], 1);
    __syncthreads();
    static_assert(32 * 512 * sizeof(unsigned short) <= kStagePlanBytes);
    auto* out      = static_cast<unsigned short*>(a.plan) + blockIdx.x * 512;
    out[tid]       = static_cast<unsigned short>(hist[tid]);
    out[tid + 256] = static_cast<unsigned short>(hist[tid + 256]);
}

__global__ __launch_bounds__(512) void file_requests(StageArgs a) {
    pdl::trigger_dependents();
    const int tid = threadIdx.x;
    pdl::wait_for_dependencies();
    int count = 0;
#pragma unroll
    for (int i = 0; i < 32; i++) count += static_cast<const unsigned short*>(a.plan)[i * 512 + tid];
    const bool used  = count != 0;
    const auto* code = used ? a.tables[0][tid] : nullptr;
    const bool miss  = used && !(code >= a.arena_begin && code < a.arena_end);
    __shared__ int score[512], queue[512];
    const int key = miss ? (count << 9) + 511 - tid : 0;
    score[tid]    = key;
    // Finish reading every bin before this block overwrites the plan.
    const int requested = __syncthreads_count(used);
    const int missing   = __syncthreads_count(miss);
    auto* plan          = static_cast<StagePlan*>(a.plan);
    if (!tid) {
        plan->count = missing;
        if (a.stats) {
            auto* s = a.stats + (a.admits ? 0 : 4);
            ++s[0];
            s[1] += requested;
            s[2] += missing;
        }
    }
    if (used) {
        int slot = 0;
        if (miss) {
#pragma unroll 16
            for (int j = 0; j < a.experts; j++) slot += score[j] > key;
        }
        auto* dst = miss ? a.staging + static_cast<std::size_t>(slot) * a.slot_bytes : nullptr;
        if (miss) {
            plan->dst[slot] = dst;
            queue[slot]     = tid;
        }
#pragma unroll
        for (int q = 0; q < kExpertPlanes; q++) {
            if (q >= a.planes) continue;
            const int row   = q % 3 * a.experts + tid;
            const auto* ptr = a.tables[q / 3][row];
            if (miss) {
                const auto* src =
                    a.chunks[q] > 0
                        ? a.fetch_bounce + static_cast<std::size_t>(slot) * a.slot_bytes + a.at[q]
                        : nullptr;
                plan->src[slot][q] = src;
                ptr                = src ? dst + a.at[q] : nullptr;
            }
            a.out[q / 3][row] = ptr;
        }
    }
    // Emit the same requests contiguously to the mapped mailbox.
    __syncthreads();
    if (tid < missing) static_cast<host_moe::FetchBox*>(a.fetch)->expert[tid] = queue[tid];
    publish_fetch(a, plan, tid);
}

// One CTA: which routed experts are held, copied (into the device cache's slot or a staging
// slot) or the CPU's; the call's tables, the device cache's tables and state, the CPU's mailbox,
// and the copy plan.
template <bool Independent, bool Admit = !Independent, bool Parallel = false>
__global__ __launch_bounds__(kStageThreads) void stage_plan_kernel(StageArgs a) {
    // In all under 32 KiB: a launch above it makes the SM share its memory out anew, which cost the
    // calls around this one more than fewer copies saved (DECISIONS 344).
    __shared__ int s_expert[kStageMaxExperts]; // distinct routed experts, by expert id
    __shared__ short s_miss[kStageMaxExperts]; // copy index; -1 held; -2 the CPU's; -3 in place;
                                               // -5 prestaged
    __shared__ std::uint8_t* s_dst[kStageMaxExperts];
    __shared__ int rows[kStageMaxExperts];    // a distinct expert's assignments
    __shared__ int order[kStageMaxExperts];   // the misses, most assignments first
    __shared__ int s_cnt[kStageMaxExperts];   // expert -> its assignments in this call
    __shared__ short s_pos[kStageMaxExperts]; // expert -> its index in s_expert, or -1
    __shared__ int s_scan[kStageThreads / 32];
    __shared__ short s_cold[Admit ? kStageMaxExperts : 1]; // the slots a miss may take, in order
    __shared__ int s_count, s_cpu_entries, s_missed, s_prestaged, s_free;
    // A programmatic dependent (launch_stage): the copy kernel may be scheduled now; this call's
    // routing (a.ids) is read only after the producer's grid has finished.
    pdl::trigger_dependents();
    const int tid = static_cast<int>(threadIdx.x);
    for (int e = tid; e < a.experts; e += blockDim.x) {
        s_cnt[e] = 0;
        s_pos[e] = -1;
    }
    if (tid == 0) s_missed = s_prestaged = 0;
    pdl::wait_for_dependencies();
    auto* plan              = static_cast<StagePlan*>(a.plan);
    const MoeDeviceCache& c = a.cache;
    // Every thread a share of the work: the assignments counted per expert, the distinct experts
    // laid out by id (a block scan), each one's table entry read and its slot marked routed. One
    // thread walking the assignments with a global read each cost ~20 us a call (RTX 5090: a
    // fully held cache 17 % under experts on the Device).
    __syncthreads();
    bool counted_first = false;
    for (int i = tid; i < a.assignments; i += blockDim.x) {
        counted_first = atomicAdd(&s_cnt[a.ids[i]], 1) == 0;
    }
    if constexpr (Admit) {
        if (a.assignments <= kStageThreads && a.fetch == nullptr && stage_held(a, counted_first)) {
            return;
        }
    }
    __syncthreads();
    const int per   = (a.experts + kStageThreads - 1) / kStageThreads;
    const int first = tid * per, last = min(first + per, a.experts);
    int mine = 0;
    for (int e = first; e < last; ++e) mine += s_cnt[e] > 0 ? 1 : 0;
    const int prefix = stage_prefix(mine, s_scan);
    {
        int j = prefix - mine;
        for (int e = first; e < last; ++e) {
            if (s_cnt[e] == 0) continue;
            s_expert[j] = e;
            rows[j]     = s_cnt[e];
            s_pos[e]    = static_cast<short>(j);
            ++j;
        }
    }
    // Counts are dead after compaction. Reuse that scratch for victim slots.
    int* victim_of = s_cnt;
    if (tid == kStageThreads - 1) s_count = prefix;
    __syncthreads();
    {
        const int n = s_count;
        for (int j = tid; j < n; j += blockDim.x) {
            const int e     = s_expert[j];
            const auto* p   = a.tables[0][e];
            const bool held = p >= a.arena_begin && p < a.arena_end; // a slot is whole
            const int pre   = held || a.prestage_slot_of == nullptr ? -1 : a.prestage_slot_of[e];
            s_miss[j]       = static_cast<short>(held       ? -1
                                                 : pre >= 0 ? -5
                                                            : -4); // -4: missed, not yet placed
            if constexpr (Admit) {
                victim_of[j] = -1;
                // Only a miss participates in the priority order.
                if (held || pre >= 0) { rows[j] = 0; }
            }
            if constexpr (Independent) { order[j] = held || pre >= 0 ? 0 : rows[j]; }
            if (pre >= 0) {
                s_dst[j] = a.prestage + static_cast<std::size_t>(pre) * a.slot_bytes;
                atomicAdd(&s_prestaged, 1);
            } else if (!held) {
                atomicAdd(&s_missed, 1);
            }
        }
    }
    __syncthreads();
    if constexpr (Independent) {
        // Independent calls with enough distinct experts can publish a
        // complete plan entry from the same lane that ranks it. A small
        // active set keeps the plane-parallel gather below.
        if (s_count >= kStageThreads / 2 && a.fetch == nullptr && a.prestage_slot_of == nullptr &&
            a.out[0] && a.out[1] && (a.planes == 6 || a.out[2])) {
            constexpr int tile = 16;
            static_assert(kStageMaxExperts % tile == 0);
            if (tid < ((-s_count) & (tile - 1))) order[s_count + tid] = 0;
            __syncthreads();
            for (int j = tid; j < s_count; j += kStageThreads) {
                const int e     = s_expert[j];
                const int count = order[j];
                int rank        = a.staging_slots;
                if (count) {
                    // Compare whole tiles before this expert with >= and those after it
                    // with >. Inactive experts have count zero, so padding cannot win.
                    rank           = 0;
                    const int base = j & ~(tile - 1);
                    for (int o = 0; o < base; o += tile) {
#pragma unroll
                        for (int i = 0; i < tile; ++i) rank += order[o + i] >= count;
                    }
#pragma unroll
                    for (int i = 0; i < tile; ++i) {
                        const int other = order[base + i];
                        rank += other > count || (other == count && base + i < j);
                    }
                    for (int o = base + tile; o < s_count; o += tile) {
#pragma unroll
                        for (int i = 0; i < tile; ++i) rank += order[o + i] > count;
                    }
                }
                const bool copy = rank < a.staging_slots;
                auto* slot =
                    copy ? a.staging + static_cast<std::size_t>(rank) * a.slot_bytes : nullptr;
                if (copy) plan->dst[rank] = slot;
#pragma unroll
                for (int q = 0; q < kExpertPlanes; ++q) {
                    if (q >= a.planes) continue;
                    const int at      = (q % 3) * a.experts + e;
                    const auto* entry = a.tables[q / 3][at];
                    if (copy) {
                        const auto* src    = bank_plane(a, q, e);
                        plan->src[rank][q] = src;
                        entry              = src ? slot + a.at[q] : nullptr;
                    }
                    a.out[q / 3][at] = entry;
                }
            }
            if (tid == 0) {
                plan->count = min(s_missed, a.staging_slots);
                if (a.stats) {
                    auto* s = a.stats + (a.admits ? 0 : 4);
                    ++s[0];
                    s[1] += s_count;
                    s[2] += s_missed;
                }
            }
            return;
        }
        // No admission or CPU split. A miss can publish its own destination:
        // higher assignment count first, breaking ties by the increasing expert id of
        // the compact list. Non-misses have zero priority and consume no slot.
        for (int j = tid; j < s_count; j += kStageThreads) {
            const int count = order[j];
            if (!count) continue;
            int rank = 0;
#pragma unroll 8
            for (int i = 0; i < s_count; ++i) {
                const int other = order[i];
                rank += other > count || (other == count && i < j);
            }
            if (rank < a.staging_slots) {
                s_miss[j] = static_cast<short>(rank);
                s_dst[j]  = a.staging + static_cast<std::size_t>(rank) * a.slot_bytes;
            } else {
                s_miss[j] = -3;
            }
        }
    }
    // The slots a call may take, coldest first: those of the experts it does not route. A slot no
    // expert has taken yet is colder than any.
    if constexpr (Admit) {
        const bool routed = a.out[0] != nullptr;
        const float heat  = routed ? call_heat(c) : 0.0F;
        if (routed) {
            for (int j = tid; j < s_count; j += kStageThreads) { c.heat[s_expert[j]] += heat; }
        }
        if (s_missed > 0) {
            // Slot -> its expert's heat, where the misses are put in order afterwards.
            int* const heat_of     = order;
            const float kTaken     = CUDART_INF_F;
            for (int sl = tid; sl < c.slots; sl += kStageThreads) {
                const int e = c.expert_of[sl];
                heat_of[sl] = __float_as_int(e < 0 ? -1.0F : s_pos[e] >= 0 ? kTaken : c.heat[e]);
            }
            if (c.slots > kStageThreads && s_missed <= 16) {
                if (tid < ((-c.slots) & 63)) heat_of[c.slots + tid] = __float_as_int(kTaken);
                stripe_cold(heat_of, c.slots, s_missed, s_cold, s_free, s_scan);
            } else {
                // At most one partial tile. The padding cannot outrank any free slot.
                constexpr int kTile = 16;
                static_assert(kStageMaxExperts % kTile == 0);
                if (tid < ((-c.slots) & (kTile - 1))) {
                    heat_of[c.slots + tid] = __float_as_int(kTaken);
                }
                __syncthreads();
                int mine = 0;
                for (int sl = tid; sl < c.slots; sl += kStageThreads) {
                    const float own = __int_as_float(heat_of[sl]);
                    if (own == kTaken) continue;
                    ++mine;
                    // Only our tile straddles the boundary between the two tie rules.
                    const int base = sl & ~(kTile - 1);
                    int rank       = 0;
                    for (int o = 0; o < base; o += kTile) {
#pragma unroll
                        for (int i = 0; i < kTile; ++i) {
                            rank += __int_as_float(heat_of[o + i]) <= own;
                        }
                    }
#pragma unroll
                    for (int i = 0; i < kTile; ++i) {
                        const float other = __int_as_float(heat_of[base + i]);
                        rank += other < own || (other == own && base + i < sl);
                    }
                    for (int o = base + kTile; o < c.slots; o += kTile) {
#pragma unroll
                        for (int i = 0; i < kTile; ++i) {
                            rank += __int_as_float(heat_of[o + i]) < own;
                        }
                    }
                    if (rank < s_missed) { s_cold[rank] = static_cast<short>(sl); }
                }
                const int up_to = stage_prefix(mine, s_scan);
                if (tid == kStageThreads - 1) { s_free = up_to; }
            }
        }
        __syncthreads(); // every thread has read the count
        if (routed) { count_call(a, heat); }
        // With no CPU split, miss r takes cold slot r, then staging slot r - s_free.
        // Equal counts keep expert ID order, as in the serial insertion below.
        if (a.mailbox == nullptr && s_missed > 0) {
            for (int j = tid; j < s_count; j += kStageThreads) {
                const int count = rows[j];
                if (!count) continue;
                int rank = 0;
#pragma unroll 8
                for (int i = 0; i < s_count; ++i) {
                    const int other = rows[i];
                    rank += other > count || (other == count && i < j);
                }
                if (rank < s_free) {
                    const int slot = s_cold[rank];
                    victim_of[j]   = slot;
                    s_dst[j]       = c.slot_base + static_cast<std::size_t>(slot) * c.slot_bytes;
                } else if (rank - s_free < a.staging_slots) {
                    s_dst[j] = a.staging + static_cast<std::size_t>(rank - s_free) * a.slot_bytes;
                } else {
                    s_miss[j] = -3;
                    continue;
                }
                s_miss[j] = static_cast<short>(rank);
            }
        }
        __syncthreads();
    }
    if constexpr (!Independent) {
        // Victim selection has released order. For the mailbox the capacity
        // decisions are sequential, but each miss can find its own rank.
        if (a.mailbox && s_missed >= 16) {
            for (int j = tid; j < s_count; j += kStageThreads) {
                if (s_miss[j] != -4) continue;
                int rank        = 0;
                const int count = rows[j];
#pragma unroll 8
                for (int i = 0; i < s_count; ++i) {
                    const int other = rows[i];
                    rank += s_miss[i] == -4 && (other > count || (other == count && i < j));
                }
                order[rank] = j;
            }
            __syncthreads();
        }
    }
    const bool split = Parallel && s_missed >= 32 && s_missed <= kStageThreads;
    if constexpr (Parallel) {
        static_assert(!Independent && host_moe::kMaxEntries < 65536);
        if (split) {
            const int bus =
                s_missed < a.cpu_min_misses ? s_missed : s_missed * a.pcie_share256 / 256;
            if (tid < 32) {
                int free = host_moe::kMaxEntries, handed = 0;
                // Each miss is an indivisible run. Skip a run too
                // large even at the start of the batch. At the first
                // failing prefix, skip that run and retry the suffix.
                // Its smaller entries can still fit.
                for (int base = bus; base < s_missed && free;) {
                    const int rank = base + tid;
                    const int j    = rank < s_missed ? order[rank] : -1;
                    const int n    = j >= 0 ? rows[j] : 0;
                    const int take = n <= free ? n : 0;
                    int sum        = take;
#pragma unroll
                    for (int d = 1; d < 32; d *= 2) {
                        const int x = __shfl_up_sync(0xffffffffu, sum, d);
                        if (tid >= d) sum += x;
                    }
                    const unsigned votes = __ballot_sync(0xffffffffu, sum > free);
                    const bool fits      = take > 0 && sum <= free;
                    if (fits) s_miss[j] = -2;
                    const int stop     = votes ? __ffs(votes) - 1 : 32;
                    const int accepted = __shfl_sync(0xffffffffu, sum, (stop - 1) & 31);
                    free -= accepted;
                    handed += __popc(__ballot_sync(0xffffffffu, fits));
                    base += votes ? stop + 1 : 32;
                }
                // The low half holds at most 64 entries. The
                // high half counts the handed-off experts.
                if (!tid) s_cpu_entries = (handed << 16) | (host_moe::kMaxEntries - free);
            }
            __syncthreads();
            const int j    = tid < s_missed ? order[tid] : -1;
            const bool gpu = j >= 0 && s_miss[j] != -2;
            // A stable prefix of the remaining ranks preserves
            // cold-slot priority ahead of the staging area.
            const int placement = stage_prefix(int(gpu), s_scan) - 1;
            if (gpu) {
                const int free = Admit ? s_free : 0;
                if (placement < free) {
                    const int slot = s_cold[placement];
                    victim_of[j]   = slot;
                    s_dst[j]       = c.slot_base + static_cast<std::size_t>(slot) * c.slot_bytes;
                    s_miss[j]      = static_cast<short>(placement);
                } else if (placement - free < a.staging_slots) {
                    s_dst[j] =
                        a.staging + static_cast<std::size_t>(placement - free) * a.slot_bytes;
                    s_miss[j] = static_cast<short>(placement);
                } else {
                    s_miss[j] = -3;
                }
            }
        }
    }

    if (tid == 0) {
        const int n = s_count, missed = s_missed;
        int cpu = 0, m = 0, cpu_rows = 0;
        if (split) {
            cpu                 = s_cpu_entries >> 16;
            cpu_rows            = s_cpu_entries & 65535;
            const int available = Admit ? s_free : 0;
            m                   = min(available, missed - cpu) +
                min(max(0, missed - cpu - available), a.staging_slots);
        } else if constexpr (Independent) {
            if (a.fetch != nullptr && missed > a.staging_slots) {
                printf("moe: a file-resident call misses more experts than %d slots\n",
                       a.staging_slots);
                __trap();
            }
            m = min(missed, a.staging_slots);
        } else if (Admit && a.mailbox == nullptr && missed > 0) {
            const int taken = min(s_free, missed);
            m               = taken + min(missed - taken, a.staging_slots);
            if (a.fetch != nullptr && m < missed) {
                printf("moe: a file-resident call misses more experts than %d slots\n",
                       a.staging_slots);
                __trap();
            }
        } else if (missed > 0) {
            // The PCIe share of the misses, those with the most tokens first (Basalt's
            // bus_by_rows); the rest the CPU's when there is a pool, as many assignments as its
            // mailbox takes.
            if (!a.mailbox || missed < 16) {
                int k = 0;
                for (int j = 0; j < n; ++j) {
                    if (s_miss[j] != -4) continue;
                    int at = k++;
                    while (at > 0 && rows[order[at - 1]] < rows[j]) {
                        order[at] = order[at - 1];
                        --at;
                    }
                    order[at] = j;
                }
            }
            const int bus = a.mailbox == nullptr || a.fetch != nullptr || missed < a.cpu_min_misses
                                ? missed
                                : (missed * a.pcie_share256) / 256;

            for (int r = bus; r < missed; ++r) {
                const int j = order[r];
                if (cpu_rows + rows[j] > host_moe::kMaxEntries) continue;
                s_miss[j] = -2;
                cpu_rows += rows[j];
                ++cpu;
            }
            // Where each copy goes: (device cache) the coldest slot left, whose expert's entries go
            // back to the bank and the newcomer's to the slot; else a staging slot; else nowhere
            // (read in place).
            int staged = 0, taken = 0;
            for (int r = 0; r < missed; ++r) {
                const int j = order[r];
                if (s_miss[j] != -4) continue;
                const int victim = Admit && taken < s_free ? s_cold[taken++] : -1;
                if (victim < 0) {
                    if (staged >= a.staging_slots) {
                        if (a.fetch != nullptr) {
                            printf("moe: a file-resident call misses more experts than %d slots\n",
                                   a.staging_slots);
                            __trap();
                        }
                        s_miss[j] = -3;
                        continue;
                    }
                    s_dst[j]  = a.staging + static_cast<std::size_t>(staged++) * a.slot_bytes;
                    s_miss[j] = static_cast<short>(m++);
                    continue;
                }
                // Its table writes can run beside those of all other victims after the barrier.
                victim_of[j]       = victim;
                std::uint8_t* slot = c.slot_base + static_cast<std::size_t>(victim) * c.slot_bytes;
                s_dst[j]           = slot;
                s_miss[j]          = static_cast<short>(m++);
            }
        }
        if (a.stats != nullptr) {
            // A call the cache admits from (a decode's) apart from a prompt's wide one, whose
            // misses are not admitted and so are no measure of the cache.
            unsigned long long* s = a.stats + (a.admits ? 0 : 4);
            s[0] += 1;
            s[1] += static_cast<unsigned long long>(n);
            s[2] += static_cast<unsigned long long>(missed - cpu + s_prestaged);
            s[3] += static_cast<unsigned long long>(cpu);
        }
        s_cpu_entries = cpu_rows;
        plan->count   = m;
    }
    __syncthreads();
    const int n = s_count;
    if constexpr (Admit) {
        for (int j = tid; j < n; j += kStageThreads) {
            const int victim = victim_of[j];
            if (victim < 0) continue;
            const int e   = s_expert[j];
            const int old = c.expert_of[victim];
            auto* slot    = s_dst[j];
            for (int q = 0; q < a.planes; ++q) {
                auto** t      = const_cast<const std::uint8_t**>(a.tables[q / 3]);
                const int row = (q % 3) * a.experts;
                if (old >= 0) { t[row + old] = bank_plane(a, q, old); }
                t[row + e] = c.plane[q] ? slot + a.at[q] : nullptr;
            }
            if (old >= 0) { c.slot_of[old] = -1; }
            c.slot_of[e]        = victim;
            c.expert_of[victim] = e;
        }
    }
    // Publish replacement tables before other threads gather call pointers.
    if constexpr (Admit) {
        if (c.slots > 0) { __syncthreads(); }
    }
    // The call's tables: a held expert keeps its entries, a copied one its destination's, a CPU
    // one the zero expert's (its GPU share of the sum is zero). The copy plan.
    for (int x = tid; x < n * a.planes; x += blockDim.x) {
        const int i = x / a.planes, q = x % a.planes;
        const int e    = s_expert[i];
        const int bank = q / 3, plane = q % 3;
        const std::uint8_t* src = bank_plane(a, q, e);
        if (a.fetch != nullptr && s_miss[i] >= 0) {
            src = a.chunks[q] > 0 ? a.fetch_bounce +
                                        static_cast<std::size_t>(s_miss[i]) * a.slot_bytes + a.at[q]
                                  : nullptr;
            if (q == 0) static_cast<host_moe::FetchBox*>(a.fetch)->expert[s_miss[i]] = e;
        }
        const std::uint8_t* dst = a.tables[bank][plane * a.experts + e];
        if (a.out[bank] == nullptr) { // a prefetch: the plan only, no call tables
            if (s_miss[i] >= 0) {
                plan->src[s_miss[i]][q] = src;
                if (q == 0) plan->dst[s_miss[i]] = s_dst[i];
            }
            continue;
        }
        if (s_miss[i] >= 0) {
            dst                     = src != nullptr ? s_dst[i] + a.at[q] : nullptr;
            plan->src[s_miss[i]][q] = src;
            if (q == 0) plan->dst[s_miss[i]] = s_dst[i];
        } else if (s_miss[i] == -5) {
            dst = src != nullptr ? s_dst[i] + a.at[q] : nullptr;
        } else if (s_miss[i] == -2) {
            dst = src != nullptr ? a.zero : nullptr;
        }
        a.out[bank][plane * a.experts + e] = dst;
    }
    // A file-resident layer's fetches, then the sequence word (0: nothing to fetch).
    if (a.fetch != nullptr) { publish_fetch(a, plan, tid); }
    // The CPU's entries and activations, then the sequence word.
    if (!Independent && a.mailbox != nullptr) {
        auto* box = static_cast<host_moe::Mailbox*>(a.mailbox);
        if (tid < 32) {
            // Preserve assignment order, including repeated tokens, while coalescing
            // the CPU mailbox writes by field. Capacity was reserved above by expert.
            int entries = 0;
            for (int base = 0; s_cpu_entries > 0 && base < a.assignments; base += 32) {
                const int i         = base + tid;
                const int expert    = i < a.assignments ? a.ids[i] : 0;
                const bool emit     = i < a.assignments && s_miss[s_pos[expert]] == -2;
                const unsigned mask = __ballot_sync(0xffffffffu, emit);
                if (emit) {
                    const int slot    = entries + __popc(mask & ((1u << tid) - 1u));
                    box->expert[slot] = expert;
                    box->token[slot]  = i / a.top_k;
                    box->weight[slot] = a.weights[i];
                }
                entries += __popc(mask);
            }
            if (tid == 0) {
                box->layer   = a.layer;
                box->tokens  = a.tokens;
                box->entries = s_cpu_entries;
            }
        }
        if (s_cpu_entries > 0) {
            auto* x = reinterpret_cast<std::uint16_t*>(static_cast<char*>(a.mailbox) + a.x_offset);
            // The mailbox is mapped host memory. Use whole sixteen-byte writes
            // when both ends are aligned and the call fills the last packet.
            const int values = a.tokens * a.hidden;
            if (values % 8 == 0 &&
                ((reinterpret_cast<std::uintptr_t>(a.x) | reinterpret_cast<std::uintptr_t>(x)) &
                 15) == 0) {
                for (int v = tid; v < values / 8; v += blockDim.x)
                    reinterpret_cast<uint4*>(x)[v] = reinterpret_cast<const uint4*>(a.x)[v];
            } else {
                for (int v = tid; v < values; v += blockDim.x) x[v] = a.x[v];
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
                const unsigned seq = a.state[0] + 1;
                a.state[0]         = seq;
                a.state[1]         = seq;
                box->seq           = seq;
                __threadfence_system();
            }
        } else if (tid == 0) {
            a.state[1] = 0;
        }
    }
}

// An active expert publishes either its original entry or one address
// in the prestaged slot for each nonempty plane. Only totals are needed.
__device__ __forceinline__ void publish_prestaged(const StageArgs& a, bool used) {
    const int tid    = threadIdx.x;
    const auto* code = used ? a.tables[0][tid] : nullptr;
    const bool miss  = used && !(code >= a.arena_begin && code < a.arena_end);
    const int slot   = miss ? a.prestage_slot_of[tid] : -1;
    if (used) {
#pragma unroll
        for (int q = 0; q < kExpertPlanes; ++q) {
            if (q >= a.planes) continue;
            const int row   = q % 3 * a.experts + tid;
            const auto* ptr = a.tables[q / 3][row];
            if (slot >= 0) {
                const bool present = a.cache.slots > 0
                                         ? (a.cache.plane[q] != 0 && a.cache.bank[q] != nullptr)
                                         : ptr != nullptr;
                ptr = present ? a.prestage + static_cast<std::size_t>(slot) * a.slot_bytes + a.at[q]
                              : nullptr;
            }
            a.out[q / 3][row] = ptr;
        }
    }
    if (tid == 0) static_cast<StagePlan*>(a.plan)->count = 0;
    if (a.stats) {
        const int requested = __syncthreads_count(used);
        const int missing   = __syncthreads_count(miss);
        if (tid == 0) {
            auto* stats = a.stats + (a.admits ? 0 : 4);
            ++stats[0];
            stats[1] += requested;
            stats[2] += missing;
        }
    }
}

template <int Threads>
__global__ __launch_bounds__(Threads) void consume_direct_kernel(StageArgs a) {
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    // Publish every page in parallel, even when a bank has
    // many words per original CTA thread. One owner per expert.
    static_assert(Threads <= kStageMaxExperts);
    __shared__ int active[Threads];
    const int tid = threadIdx.x;
    active[tid]   = 0;
    __syncthreads();
    for (int i = tid; i < a.assignments; i += Threads) atomicExch(&active[a.ids[i]], 1);
    __syncthreads();
    const bool used = tid < a.experts && active[tid] != 0;
    publish_prestaged(a, used);
}

// A prestaged call never fills its own copy plan. Reserve its header
// and use 32 byte maps of 512 expert flags in the idle plan body.
__global__ __launch_bounds__(256) void mark_routes(StageArgs a) {
    pdl::trigger_dependents();
    __shared__ int active[512];
    const int tid     = threadIdx.x;
    active[tid]       = 0;
    active[tid + 256] = 0;
    pdl::wait_for_dependencies();
    __syncthreads();
#pragma unroll 4
    for (int i = blockIdx.x * 256 + tid; i < a.assignments; i += 32 * 256) {
        atomicExch(&active[a.ids[i]], 1);
    }
    __syncthreads();
    static_assert(16 + 32 * 512 <= kStagePlanBytes);
    auto* out      = static_cast<std::uint8_t*>(a.plan) + 16 + blockIdx.x * 512;
    out[tid]       = active[tid];
    out[tid + 256] = active[tid + 256];
}

__global__ __launch_bounds__(512) void consume_parallel(StageArgs a) {
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int tid    = threadIdx.x;
    const auto* bins = static_cast<const std::uint8_t*>(a.plan) + 16;
    int seen         = 0;
#pragma unroll
    for (int b = 0; b < 32; ++b) seen |= bins[512 * b + tid];
    const bool used = seen != 0;
    publish_prestaged(a, used);
}

// Every emitted job covers a positive run of one expert. Repeated
// jobs are idempotent and a prestaged lookup only needs membership.
__global__ __launch_bounds__(kStageThreads) void consume_job_set(StageArgs a, const int* jobs,
                                                                 const int* total) {
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int tid = threadIdx.x;
    const int n   = *total;
    __shared__ int used[kStageThreads];
    used[tid] = 0;
    __syncthreads();
#pragma unroll 4
    for (int j = tid; j < n; j += kStageThreads) atomicExch(used + jobs[j], 1);
    __syncthreads();
    publish_prestaged(a, used[tid] != 0);
}

// Wide call consuming a previously prestaged bank. With no staging destination
// or admission left, an uncovered expert stays at its original address.
__global__ __launch_bounds__(kStageThreads) void consume_prestaged_kernel(StageArgs a) {
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    __shared__ int active[kStageMaxExperts];

    const int tid = threadIdx.x;
    for (int e = tid; e < a.experts; e += kStageThreads) { active[e] = 0; }
    __syncthreads();
    for (int i = tid; i < a.assignments; i += kStageThreads) { atomicExch(&active[a.ids[i]], 1); }
    __syncthreads();
    int touched = 0, missed = 0;
    for (int e = tid; e < a.experts; e += kStageThreads) {
        if (!active[e]) continue;
        ++touched;
        const auto* p   = a.tables[0][e];
        const bool held = p >= a.arena_begin && p < a.arena_end;
        const int sl    = held ? -1 : a.prestage_slot_of[e];
        if (!held) ++missed;
        for (int q = 0; q < a.planes; ++q) {
            const int row   = (q % 3) * a.experts + e;
            const auto* ptr = a.tables[q / 3][row];
            if (sl >= 0) {
                ptr = bank_plane(a, q, e) != nullptr
                          ? a.prestage + static_cast<std::size_t>(sl) * a.slot_bytes + a.at[q]
                          : nullptr;
            }
            a.out[q / 3][row] = ptr;
        }
    }
    if (tid == 0) { static_cast<StagePlan*>(a.plan)->count = 0; }
    if (a.stats != nullptr) {
        __shared__ int totals[kStageThreads / 32];
        const int counts = stage_prefix((missed << 16) | touched, totals);
        if (tid == kStageThreads - 1) {
            auto* stats = a.stats + (a.admits ? 0 : 4);
            ++stats[0];
            stats[1] += counts & 0xffff;
            stats[2] += counts >> 16;
        }
    }
}

// Prestaging preserves ascending expert order until the bank fills.
// One lane per expert. The number of cold experts in preceding warps,
// plus those in lower lanes, is its slot before the capacity check.
template <int Threads>
__global__ __launch_bounds__(Threads) void ballot_prestage_kernel(StageArgs a, int* slot_of) {
    static_assert(Threads == 256 || Threads == 512 || Threads == 1024);
    __shared__ int counts[Threads / 32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const auto* p   = tid < a.experts ? a.tables[0][tid] : nullptr;
    const bool miss = tid < a.experts && !(p >= a.arena_begin && p < a.arena_end);
    const auto cold = __ballot_sync(0xffffffffu, miss);
    if (lane == 0) counts[warp] = __popc(cold);
    __syncthreads();
    int slot = __popc(cold & ((1u << lane) - 1u));
    if constexpr (Threads == kStageThreads) {
#pragma unroll
        for (int w = 0; w < Threads / 32 - 1; ++w)
            if (w < warp) slot += counts[w];
    } else {
        // At 16 or 32 warps the serial prefix would take up to 31
        // dependent adds. Sum preceding warp counts in parallel. In
        // a 16-warp CTA each half sums separately, then lane zero
        // broadcasts the result from the lower half.
        int count = lane < warp ? counts[lane] : 0;
#pragma unroll
        for (int d = Threads / 64; d > 0; d >>= 1) count += __shfl_xor_sync(0xffffffffu, count, d);
        slot += __shfl_sync(0xffffffffu, count, 0);
    }
    auto* plan = static_cast<StagePlan*>(a.plan);
    if (tid == Threads - 1) plan->count = min(slot + int(miss), a.staging_slots);
    if (tid >= a.experts) return;
    const bool place = miss && slot < a.staging_slots;
    slot_of[tid]     = place ? slot : -1;
    if (!place) return;
    plan->dst[slot] = a.staging + static_cast<std::size_t>(slot) * a.slot_bytes;
#pragma unroll
    for (int q = 0; q < kExpertPlanes; ++q)
        if (q < a.planes) plan->src[slot][q] = bank_plane(a, q, tid);
}

__device__ __forceinline__ void wait_fetch(const volatile unsigned* word, unsigned seq) {
    const long long t0 = clock64();
    unsigned spins     = 0;
    while (*word != seq) {
        __nanosleep(200);
        if ((++spins & 0xFFFFU) == 0 && clock64() - t0 > 20'000'000'000LL) {
            printf("moe: the expert readers did not answer call %u\n", seq);
            __trap();
        }
    }
    __threadfence_system();
}

constexpr int kPromptBlocks = 32;

// An offload tile only gets jobs after staging. Reuse the pre-copy plan
// allocation for a small matrix of partial histograms until the merge.
__global__ __launch_bounds__(512) void count_prompt(StageArgs a) {
    pdl::trigger_dependents();
    __shared__ int hist[512];
    const int tid = threadIdx.x;
    hist[tid]     = 0;
    pdl::wait_for_dependencies();
    __syncthreads();
#pragma unroll 4
    for (int i = blockIdx.x * 512 + tid; i < a.assignments; i += kPromptBlocks * 512) {
        atomicAdd(hist + a.ids[i], 1);
    }
    __syncthreads();
    static_assert(kPromptBlocks * 512 * sizeof(int) <= kStagePlanBytes);
    static_cast<int*>(a.plan)[blockIdx.x * 512 + tid] = hist[tid];
}

__global__ __launch_bounds__(512) void merge_prompt(StageArgs a) {
    pdl::trigger_dependents();
    const int tid = threadIdx.x;
    pdl::wait_for_dependencies();
    const int* bins = static_cast<int*>(a.plan);
    int own         = 0;
#pragma unroll
    for (int i = 0; i < kPromptBlocks; ++i) own += bins[i * 512 + tid];
    __shared__ int score[512];
    const auto* code = own ? a.tables[0][tid] : nullptr;
    const bool miss  = own && !(code >= a.arena_begin && code < a.arena_end);
    score[tid]       = miss ? (own << 9) + 511 - tid : 0;
    // The first collective fences the whole CTA before any thread
    // starts reusing histogram storage as the published copy plan.
    const int touched = __syncthreads_count(own > 0);
    const int missed  = __syncthreads_count(miss);
    auto* plan        = static_cast<StagePlan*>(a.plan);
    if (!tid) {
        plan->count = min(missed, a.staging_slots);
        if (a.stats) {
            auto* s = a.stats + (a.admits ? 0 : 4);
            ++s[0];
            s[1] += touched;
            s[2] += missed;
        }
    }
    if (!own) return;
    const int key = score[tid];
    int rank      = 0;
    if (miss) {
#pragma unroll 16
        for (int i = 0; i < a.experts; ++i) rank += score[i] > key;
    }
    const bool copy = miss && rank < a.staging_slots;
    auto* dst       = copy ? a.staging + static_cast<std::size_t>(rank) * a.slot_bytes : nullptr;
    if (copy) plan->dst[rank] = dst;
#pragma unroll
    for (int q = 0; q < kExpertPlanes; q++) {
        if (q >= a.planes) continue;
        const int row   = q % 3 * a.experts + tid;
        const auto* ptr = a.tables[q / 3][row];
        if (copy) {
            const auto* src    = bank_plane(a, q, tid);
            plan->src[rank][q] = src;
            ptr                = src ? dst + a.at[q] : nullptr;
        }
        a.out[q / 3][row] = ptr;
    }
}

// The plan's copies, 16 bytes a thread over the whole grid.
__device__ __forceinline__ void copy_plan(const StageArgs& a, const StagePlan* plan) {
    const std::int64_t per   = a.chunks_per_expert;
    const std::int64_t total = per * plan->count;
    for (std::int64_t c = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         c < total; c += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int m    = static_cast<int>(c / per);
        std::int64_t r = c - static_cast<std::int64_t>(m) * per;
        int q          = 0;
        while (r >= a.chunks[q]) {
            r -= a.chunks[q];
            ++q;
        }
        const auto* src = reinterpret_cast<const uint4*>(plan->src[m][q]) + r;
        auto* dst       = reinterpret_cast<uint4*>(plan->dst[m] + a.at[q]) + r;
        *dst            = *src;
    }
}

__global__ __launch_bounds__(kStageThreads) void stage_copy_kernel(StageArgs a) {
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    copy_plan(a, static_cast<const StagePlan*>(a.plan));
}

// The table entries of the experts in the slots [first, first + count): the bank's planes while the
// slots are lent, the slots' again when `back`, whose copies the plan then lists.
__global__ __launch_bounds__(kStageThreads) void lend_kernel(StageArgs a, int first, int count,
                                                             bool back) {
    auto* plan = static_cast<StagePlan*>(a.plan);
    if (back && threadIdx.x == 0) { plan->count = count; }
    for (int x = threadIdx.x; x < count * a.planes; x += blockDim.x) {
        const int i = x / a.planes, q = x % a.planes, slot = first + i;
        std::uint8_t* const at  = a.cache.slot_base + static_cast<std::size_t>(slot) * a.slot_bytes;
        const int e             = a.cache.expert_of[slot];
        const std::uint8_t* own = e >= 0 && a.chunks[q] > 0 ? bank_plane(a, q, e) : nullptr;
        if (back) {
            // A slot no expert has taken yet: any expert's bytes, which no table names.
            plan->src[i][q] = a.chunks[q] > 0 ? bank_plane(a, q, e >= 0 ? e : 0) : nullptr;
            if (q == 0) { plan->dst[i] = at; }
        }
        if (e < 0) { continue; }
        const std::uint8_t* const entry = back && own != nullptr ? at + a.at[q] : own;
        const_cast<const std::uint8_t**>(a.tables[q / 3])[(q % 3) * a.experts + e] = entry;
    }
}

// One independent CTA per layer. Ownership is live device state,
// read in stream order. The descriptor only carries its address.
static_assert(sizeof(LoanBatch) <= 4096);

__global__
__launch_bounds__(kStageThreads) void lend_layers(const __grid_constant__ LoanBatch batch) {
    const LoanEntry& row = batch.layers[blockIdx.x];
    for (int slot = threadIdx.x; slot < row.count; slot += blockDim.x) {
        const int e = row.owner[slot];
        if (e < 0) continue;
#pragma unroll
        for (int q = 0; q < kExpertPlanes; ++q) {
            if (q >= row.planes) continue;
            const auto* source       = row.source[q];
            const std::size_t stride = row.stride[q];
            row.table[q / 3][(q % 3) * row.experts + e] =
                source && stride ? source + static_cast<std::size_t>(e) * stride : nullptr;
        }
    }
}

// Load each owner once. On return an empty slot still needs a source,
// although none of the table entries will name the copy.
template <bool Back>
__global__ __launch_bounds__(kStageThreads) void lend_slots(StageArgs a, int first, int count) {
    auto* plan = static_cast<StagePlan*>(a.plan);
    if (Back && threadIdx.x == 0) plan->count = count;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const int slot = first + i;
        const int e    = a.cache.expert_of[slot];
        auto* const at = a.cache.slot_base + static_cast<std::size_t>(slot) * a.slot_bytes;
        if constexpr (Back)
            plan->dst[i] = at;
        else if (e < 0)
            continue;
#pragma unroll
        for (int q = 0; q < kExpertPlanes; ++q) {
            if (q >= a.planes) continue;
            const auto* src = a.chunks[q] > 0 ? bank_plane(a, q, e >= 0 ? e : 0) : nullptr;
            if constexpr (Back) plan->src[i][q] = src;
            if (e >= 0) {
                auto* table                    = const_cast<const std::uint8_t**>(a.tables[q / 3]);
                table[(q % 3) * a.experts + e] = Back && src ? at + a.at[q] : src;
            }
        }
    }
}

// The file-backed path only. Up to eight groups share the original
// grid's 128 KiB of in-flight reads. Each consumes a fixed stripe of
// the completion queue. No CTA waits for work from another CTA.
__global__ __launch_bounds__(kStageThreads) void stage_fetch_kernel(StageArgs a) {
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const unsigned seq = a.fetch_state[1];
    if (seq == 0) return;
    const auto* plan = static_cast<const StagePlan*>(a.plan);
    const auto* box  = static_cast<const host_moe::FetchBox*>(a.fetch);
    const int parts  = plan->parts;
    if (parts == 1) {
        if (threadIdx.x == 0) wait_fetch(&box->done, seq);
        __syncthreads();
        copy_plan(a, plan);
        return;
    }
    const int jobs   = parts * plan->count;
    const int groups = min(static_cast<int>(gridDim.x), min(jobs, 8));
    const int group  = blockIdx.x % groups;
    const int blocks = (static_cast<int>(gridDim.x) - group + groups - 1) / groups;
    const int stride = blocks * kStageThreads;
    const int start  = (blockIdx.x / groups) * kStageThreads + threadIdx.x;
    __shared__ int ticket;
    for (int j = group; j < jobs; j += groups) {
        if (threadIdx.x == 0) {
            wait_fetch(&box->ready[j].seq, seq);
            ticket = box->ready[j].index;
        }
        __syncthreads();
        const int work = ticket;
        __syncthreads(); // no overwrite until the whole CTA took this ticket
        const int m             = work / parts;
        const std::int64_t base = (work % parts) * host_moe::kFetchRange;
        for (int q = 0; q < a.planes; ++q) {
            // Plane boundaries and offsets are multiples of 16 bytes.
            const auto begin = base - static_cast<std::int64_t>(a.at[q]);
            const auto end   = begin + host_moe::kFetchRange;
            if (end <= 0) continue;
            const auto first = start + (begin > 0 ? begin / 16 : 0);
            const auto limit = end / 16 < a.chunks[q] ? end / 16 : a.chunks[q];
            if (first >= limit) continue;
            const auto* src = reinterpret_cast<const uint4*>(plan->src[m][q]);
            auto* dst       = reinterpret_cast<uint4*>(plan->dst[m] + a.at[q]);
            for (auto r = first; r < limit; r += stride) dst[r] = src[r];
        }
    }
    // A following plan may reuse the mailbox only after all readers
    // have finished this request, including the final publication.
    if (threadIdx.x == 0) wait_fetch(&box->done, seq);
    __syncthreads();
}

constexpr int kMergeThreads = 256;
constexpr int kSumsPerLane  = 4;
constexpr int kSumsPerBlock = kMergeThreads * kSumsPerLane;

// Waits for the pool's done word to reach this call's sequence (state[1]; 0: no CPU experts),
// then adds the pool's sums into out. Every CTA's thread 0 waits; ~10 s without an answer traps
// (a pool that died would otherwise hang the stream).
template <bool Packed>
__global__ void cpu_merge_kernel(const void* mailbox, std::size_t y_offset, const unsigned* state,
                                 std::uint16_t* out, int count) {
    const unsigned seq = state[1];
    if (seq == 0) return;
    __shared__ int ok;
    if (threadIdx.x == 0) {
        const auto* box    = static_cast<const host_moe::Mailbox*>(mailbox);
        const long long t0 = clock64();
        unsigned spins     = 0;
        while (box->done != seq) {
            __nanosleep(100);
            if ((++spins & 0xFFFFU) == 0 && clock64() - t0 > 20'000'000'000LL) {
                printf("moe: the CPU experts did not answer call %u\n", seq);
                __trap();
            }
        }
        __threadfence_system();
        ok = 1;
    }
    __syncthreads();
    (void)ok;
    const auto* y   = reinterpret_cast<const float*>(static_cast<const char*>(mailbox) + y_offset);
    const int first = (blockIdx.x * blockDim.x + threadIdx.x) * kSumsPerLane;
    if constexpr (Packed) {
        // Group four packets to amortize the mapped completion poll and
        // system fence. All packets are whole and aligned on this path.
        constexpr int P = 4;
        for (int v = first; v < count; v += gridDim.x * kSumsPerBlock * P) {
            uint2 resident[P];
            float sums[P][4];
#pragma unroll
            for (int j = 0; j < P; ++j) {
                int at = v + j * kSumsPerBlock * gridDim.x;
                if (at < count) resident[j] = *reinterpret_cast<const uint2*>(out + at);
            }
#pragma unroll
            for (int j = 0; j < P; ++j) {
                int at = v + j * kSumsPerBlock * gridDim.x;
                if (at < count) {
                    asm volatile("ld.volatile.global.v4.f32 {%0,%1,%2,%3},[%4];"
                                 : "=f"(sums[j][0]), "=f"(sums[j][1]), "=f"(sums[j][2]),
                                   "=f"(sums[j][3])
                                 : "l"(y + at)
                                 : "memory");
                }
            }
#pragma unroll
            for (int j = 0; j < P; ++j) {
                int at = v + j * kSumsPerBlock * gridDim.x;
                if (at >= count) continue;
                uint2 result;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    auto pair = __bfloat1622float2(
                        reinterpret_cast<const __nv_bfloat162*>(&resident[j])[i]);
                    reinterpret_cast<__nv_bfloat162*>(&result)[i] =
                        __floats2bfloat162_rn(pair.x + sums[j][i * 2], pair.y + sums[j][i * 2 + 1]);
                }
                *reinterpret_cast<uint2*>(out + at) = result;
            }
        }
        return;
    }
    for (int v = first; v < count; v += gridDim.x * kSumsPerBlock) {
        float sums[kSumsPerLane];
        if (v + kSumsPerLane <= count && (reinterpret_cast<std::uintptr_t>(y) & 15U) == 0) {
            // The pool aligns its mapped plane to 256 bytes. Preserve volatile
            // reads after the system fence while issuing one packet per lane.
            asm volatile("ld.volatile.global.v4.f32 {%0,%1,%2,%3},[%4];"
                         : "=f"(sums[0]), "=f"(sums[1]), "=f"(sums[2]), "=f"(sums[3])
                         : "l"(y + v)
                         : "memory");
#pragma unroll
            for (int i = 0; i < kSumsPerLane; ++i) {
                const float sum = __bfloat162float(__ushort_as_bfloat16(out[v + i])) + sums[i];
                out[v + i]      = __bfloat16_as_ushort(__float2bfloat16(sum));
            }
        } else {
            const volatile float* tail = y;
            for (int i = v; i < min(count, v + kSumsPerLane); ++i) {
                const float sum = __bfloat162float(__ushort_as_bfloat16(out[i])) + tail[i];
                out[i]          = __bfloat16_as_ushort(__float2bfloat16(sum));
            }
        }
    }
}

// A tiled prompt has no jobs yet. Its smaller banks can hold the
// 32 partial histograms in 16 KiB, even for an incomplete final stripe.
__global__ __launch_bounds__(256) void count_tiled_routes(StageArgs a) {
    pdl::trigger_dependents();
    __shared__ unsigned hist[256];
    const int tid = threadIdx.x;
    hist[tid]     = 0;
    pdl::wait_for_dependencies();
    __syncthreads();
#pragma unroll 4
    for (int i = blockIdx.x * 256 + tid; i < a.assignments; i += 32 * 256) {
        atomicAdd(hist + a.ids[i], 1U);
    }
    __syncthreads();
    static_assert(32 * 256 * sizeof(unsigned short) <= kStagePlanBytes);
    static_cast<unsigned short*>(a.plan)[blockIdx.x * 256 + tid] = hist[tid];
}

__global__ __launch_bounds__(512) void rank_tiled_routes(StageArgs a) {
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int tid = threadIdx.x, e = tid >> 1;
    const auto* bins = static_cast<const unsigned short*>(a.plan);
    int own          = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) own += bins[i * 512 + tid];
    // Two coalesced half-sums, one in each half of this CTA.
    __shared__ int halfs[512];
    __shared__ int scores[256];
    halfs[tid] = own;
    __syncthreads();
    own               = halfs[e] + halfs[e + 256];
    const auto* code  = own ? a.tables[0][e] : nullptr;
    const bool miss   = own && !(code >= a.arena_begin && code < a.arena_end);
    const int key     = miss ? (own << 8) + 255 - e : 0;
    const bool leader = (tid & 1) == 0;
    if (leader) scores[e] = key;
    // The full CTA has finished reading plan scratch before any output.
    const int touched = __syncthreads_count(own && leader);
    const int missed  = __syncthreads_count(miss && leader);
    auto* plan        = static_cast<StagePlan*>(a.plan);
    if (!tid) {
        plan->count = min(missed, a.staging_slots);
        if (a.stats) {
            auto* s = a.stats + (a.admits ? 0 : 4);
            ++s[0];
            s[1] += touched;
            s[2] += missed;
        }
    }

    // Each lane checks a disjoint half. The priority suffix breaks
    // ties in expert order. No serial search for the next-best slot.
    int rank = 0;
#pragma unroll
    for (int i = 0; i < 128; i += 32) {
        unsigned mask = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int other = scores[(tid & 1) * 128 + i + j];
            mask |= unsigned(other > key) << j;
        }
        rank += __popc(mask);
    }
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    if (!own || !leader) return;
    const bool copy = miss && rank < a.staging_slots;
    auto* dst       = copy ? a.staging + static_cast<std::size_t>(rank) * a.slot_bytes : nullptr;
    if (copy) plan->dst[rank] = dst;
#pragma unroll
    for (int q = 0; q < kExpertPlanes; ++q) {
        if (q >= a.planes) continue;
        const int row   = q % 3 * a.experts + e;
        const auto* ptr = a.tables[q / 3][row];
        if (copy) {
            const auto* src    = bank_plane(a, q, e);
            plan->src[rank][q] = src;
            ptr                = src ? dst + a.at[q] : nullptr;
        }
        a.out[q / 3][row] = ptr;
    }
}

// Widen to the expert bank's K without a separate tail memset.
// Each input and output row has a multiple of eight BF16 values.
constexpr int kPadThreads = 128;

__global__ void pad_expert_rows(const uint4* src, int width, int stride, int rows, uint4* dst) {
    const int col = blockIdx.x * kPadThreads + threadIdx.x;
    if (col >= stride) return;
    for (std::int64_t r = blockIdx.y; r < rows; r += gridDim.y)
        dst[r * stride + col] = col < width ? src[r * width + col] : make_uint4(0, 0, 0, 0);
}

} // namespace

void launch_padded_input(const void* x, int live, int k, int rows, void* out, cudaStream_t stream) {
    const auto bits = reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(out);
    // A copy engine can stream beyond L2. Keep the two original operations
    // when the combined input and output do not fit or cache size is unknown.
    const std::uint64_t bytes_per_row = (std::uint64_t(live) + k) * sizeof(std::uint16_t);
    if (bytes_per_row * rows <= device_class().l2_bytes && bits % 16 == 0 && live % 8 == 0 &&
        k % 8 == 0) {
        const dim3 grid(((k / 8) + kPadThreads - 1) / kPadThreads, std::min(rows, 65535));
        pad_expert_rows<<<grid, kPadThreads, 0, stream>>>(static_cast<const uint4*>(x), live / 8,
                                                          k / 8, rows, static_cast<uint4*>(out));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const auto pitch = sizeof(std::uint16_t) * static_cast<std::size_t>(k);
    const auto bytes = sizeof(std::uint16_t) * static_cast<std::size_t>(live);
    CUDA_CHECK(
        cudaMemcpy2DAsync(out, pitch, x, bytes, bytes, rows, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(
        cudaMemset2DAsync(static_cast<char*>(out) + bytes, pitch, 0, pitch - bytes, rows, stream));
}

void launch_stage(const StageArgs& args, int sms, bool pdl, cudaStream_t stream,
                  const PlanArgs* jobs) {
    // One 16-byte load a thread in flight, 128 KiB over the grid. A round trip takes 0.7 us, so
    // PCIe 4.0 x16 is full from 32 KiB on (RTX 3060, 3090, 4070 Ti); the rest is for a link twice
    // as fast and for a host that is slow to look up pages of 4 KiB. With more in flight the reads
    // stand in each other's way. 24 experts a call come from the driver's pages at 21.1 GiB/s to 32
    // CTAs of an RTX 3090 and at 16.3 to one an SM, 82; at 16.4 and 9.8 on an RTX 4090's host, from
    // pages of 2 MiB there at 23.4 and 21.0.
    constexpr int kCtas = 32;
    const unsigned grid = static_cast<unsigned>(std::min(sms > 0 ? sms : kCtas, kCtas));
    // No residency changes and every miss is guaranteed a slot.
    // A block sees at most 32768 IDs here, keeping every local
    // bin within 16 bits and the full shifted rank within 31 bits.
    if (args.plan && args.fetch && args.fetch_bounce && args.fetch_state && !args.mailbox &&
        (!args.cache.slots || !args.admits) && !args.prestage && !args.prestage_slot_of &&
        args.staging_slots >= args.experts && args.experts > 0 && args.experts <= 512 &&
        args.assignments >= 65536 && args.assignments <= 1048576 && args.out[0] && args.out[1] &&
        (args.planes == 6 || (args.planes == 9 && args.out[2]))) {
        CUDA_CHECK(pdl::launch({dim3(32), dim3(256), 0, stream}, pdl, false, file_routes, args));
        CUDA_CHECK(pdl::launch({dim3(1), dim3(512), 0, stream}, pdl, false, file_requests, args));
        CUDA_CHECK(pdl::launch({dim3(grid), dim3(kStageThreads), 0, stream}, pdl, false,
                               stage_fetch_kernel, args));
        return;
    }
    if (args.plan == nullptr)
        throw std::invalid_argument("moe: miss staging needs its plan scratch");
    // Independent wide calls can map the full bank to one CTA
    // and publish the same stable plan without compacting it.
    if (!args.mailbox && (!args.cache.slots || !args.admits) && !args.fetch &&
        !args.prestage_slot_of && !args.prestage && args.out[0] && args.out[1] &&
        (args.planes == 6 || (args.planes == 9 && args.out[2])) && args.experts > kStageThreads &&
        args.experts <= 1024 && args.assignments >= 4 * args.experts &&
        args.assignments <= 64 * args.experts) {
        const auto threads = args.experts <= 512 ? 512u : 1024u;
        const auto plan    = threads == 512 ? frequency_plan<512> : frequency_plan<1024>;
        CUDA_CHECK(pdl::launch({dim3(1), dim3(threads), 0, stream}, pdl, false, plan, args));
        CUDA_CHECK(pdl::launch({dim3(grid), dim3(kStageThreads), 0, stream}, pdl, false,
                               stage_copy_kernel, args));
        return;
    }
    // A top-eight prompt here has already crossed the offload tile
    // boundary. No per-tile job list is available to recover counts.
    // 32 stripes of 256 lanes keep each partial count at most 4096.
    if (args.top_k == 8 && args.experts == 256 && args.assignments > 8 * kMoeOffloadTile &&
        args.assignments <= 131072 && !args.mailbox && (!args.cache.slots || !args.admits) &&
        !args.fetch && !args.prestage_slot_of && !args.prestage && args.out[0] && args.out[1] &&
        (args.planes == 6 || (args.planes == 9 && args.out[2]))) {
        CUDA_CHECK(
            pdl::launch({dim3(32), dim3(256), 0, stream}, pdl, false, count_tiled_routes, args));
        CUDA_CHECK(
            pdl::launch({dim3(1), dim3(512), 0, stream}, pdl, false, rank_tiled_routes, args));
        CUDA_CHECK(pdl::launch({dim3(grid), dim3(kStageThreads), 0, stream}, pdl, false,
                               stage_copy_kernel, args));
        return;
    }

    // Programmatic dependents where the device has them (sm_90+): each kernel lets its consumer
    // be scheduled at its start, so the plan, the copy and the expert GEMM after them do not each
    // wait out a launch (#1572).
    const bool independent = args.mailbox == nullptr && (args.cache.slots == 0 || !args.admits);
    // Beyond every untiled call, no expert job list exists yet.
    // The nine-bit priority suffix leaves 22 signed count bits.
    if (independent && !args.prestage && !args.prestage_slot_of && !args.fetch &&
        args.assignments > kMaxTopK * kMoeOffloadTile && args.assignments < (1 << 22) &&
        args.experts > 0 && args.experts <= 512 && args.out[0] && args.out[1] &&
        (args.planes == 6 || (args.planes == 9 && args.out[2]))) {
        CUDA_CHECK(pdl::launch({dim3(kPromptBlocks), dim3(512), 0, stream}, pdl, false,
                               count_prompt, args));
        CUDA_CHECK(pdl::launch({dim3(1), dim3(512), 0, stream}, pdl, false, merge_prompt, args));
        CUDA_CHECK(pdl::launch({dim3(grid), dim3(kStageThreads), 0, stream}, pdl, false,
                               stage_copy_kernel, args));
        return;
    }
    if (independent && args.prestage != nullptr && args.prestage_slot_of != nullptr &&
        args.staging_slots == 0 && args.fetch == nullptr && args.out[0] != nullptr &&
        args.out[1] != nullptr) {
        // A single CTA would read every ID in this long prompt.
        if (args.assignments >= 131072 && args.assignments < (1 << 24) && args.experts <= 512 &&
            (args.experts > kStageThreads || args.stats)) {
            CUDA_CHECK(
                pdl::launch({dim3(32), dim3(256), 0, stream}, pdl, false, mark_routes, args));
            CUDA_CHECK(
                pdl::launch({dim3(1), dim3(512), 0, stream}, pdl, false, consume_parallel, args));
            return;
        }
        // The producer has already compacted positive jobs for this
        // exact call. Keep the ID scan for tiled calls without jobs.
        if (jobs && args.experts == kStageThreads && jobs->top_k == 8 && jobs->job_columns >= 32 &&
            jobs->ids == args.ids && jobs->assignments == args.assignments &&
            jobs->experts == args.experts && args.assignments >= 8192 &&
            args.assignments <= 32768 && jobs->job_expert && jobs->job_total &&
            (args.planes == 6 || (args.planes == 9 && args.out[2]))) {
            CUDA_CHECK(pdl::launch({dim3(1), dim3(kStageThreads), 0, stream}, pdl, false,
                                   consume_job_set, args, jobs->job_expert, jobs->job_total));
            return;
        }

        static_assert(kStageMaxExperts == 1024);
        const auto consume     = args.experts > 512             ? consume_direct_kernel<1024>
                                 : args.experts > kStageThreads ? consume_direct_kernel<512>
                                 : args.stats != nullptr ? consume_direct_kernel<kStageThreads>
                                                         : consume_prestaged_kernel;
        const unsigned threads = args.experts > 512             ? 1024
                                 : args.experts > kStageThreads ? 512
                                                                : kStageThreads;
        CUDA_CHECK(pdl::launch({dim3(1), dim3(threads), 0, stream}, pdl, false, consume, args));
        return;
    }
    // Only the untiled producer has already published row counts. Avoid
    // competing with compact schedules up to 64 assignments per expert.
    if (independent && jobs && !args.prestage && !args.prestage_slot_of && !args.fetch &&
        args.experts > 0 && args.experts <= 512 && args.assignments >= 32768 &&
        args.assignments > 64 * args.experts && args.assignments <= kMaxTopK * kMoeOffloadTile &&
        args.ids == jobs->ids && args.assignments == jobs->assignments &&
        args.experts == jobs->experts && jobs->job_count && jobs->job_expert && jobs->job_total &&
        args.out[0] && args.out[1] && (args.planes == 6 || (args.planes == 9 && args.out[2]))) {
        const PackedJobs work{jobs->job_expert, jobs->job_count, jobs->job_total};
        CUDA_CHECK(
            pdl::launch({dim3(1), dim3(512), 0, stream}, pdl, false, plan_from_jobs, args, work));
        CUDA_CHECK(pdl::launch({dim3(grid), dim3(kStageThreads), 0, stream}, pdl, false,
                               stage_copy_kernel, args));
        return;
    }
    const bool admit = args.cache.slots > 0 && args.admits;
    const bool mailbox = args.mailbox && !args.fetch && args.assignments >= 32;
    const auto plan =
        independent ? stage_plan_kernel<true>
        : mailbox
            ? (admit ? stage_plan_kernel<false, true, true> : stage_plan_kernel<false, false, true>)
        : admit ? stage_plan_kernel<false, true>
                : stage_plan_kernel<false, false>;
    CUDA_CHECK(pdl::launch({dim3(1), dim3(kStageThreads), 0, stream}, pdl, false, plan, args));
    CUDA_CHECK(pdl::launch({dim3(grid), dim3(kStageThreads), 0, stream}, pdl, false,
                           args.fetch ? stage_fetch_kernel : stage_copy_kernel, args));
}

void launch_prefetch(const StageArgs& args, int ctas, cudaStream_t stream) {
    if (args.plan == nullptr || args.out[0] != nullptr || args.out[1] != nullptr ||
        args.staging_slots != 0 || args.fetch != nullptr || args.mailbox != nullptr ||
        args.cache.slots <= 0) {
        throw std::invalid_argument("moe: a prefetch admits into the device cache only");
    }
    stage_plan_kernel<false><<<1, kStageThreads, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
    stage_copy_kernel<<<static_cast<unsigned>(std::max(1, ctas)), kStageThreads, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void launch_loan_batch(const LoanBatch& layers, int count, cudaStream_t stream) {
    lend_layers<<<count, kStageThreads, 0, stream>>>(layers);
    CUDA_CHECK(cudaGetLastError());
}

void launch_lend(const StageArgs& args, int first, int count, cudaStream_t stream) {
    // Two full slot warps amortize the serial plane loop.
    if (count >= 2 * 32) {
        lend_slots<false><<<1, kStageThreads, 0, stream>>>(args, first, count);
    } else {
        lend_kernel<<<1, kStageThreads, 0, stream>>>(args, first, count, false);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_take_back(const StageArgs& args, int first, int count, int ctas, cudaStream_t stream) {
    if (args.plan == nullptr) {
        throw std::invalid_argument("moe: slots come back by a copy plan");
    }
    // Two full slot warps amortize the serial plane loop.
    if (count >= 2 * 32) {
        lend_slots<true><<<1, kStageThreads, 0, stream>>>(args, first, count);
    } else {
        lend_kernel<<<1, kStageThreads, 0, stream>>>(args, first, count, true);
    }
    CUDA_CHECK(cudaGetLastError());
    stage_copy_kernel<<<static_cast<unsigned>(std::max(1, ctas)), kStageThreads, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void launch_prestage(const StageArgs& args, int* slot_of, int ctas, cudaStream_t stream) {
    if (args.plan == nullptr || slot_of == nullptr || args.staging == nullptr)
        throw std::invalid_argument("moe: prestaging needs its bank, plan and slot map");
    if (args.fetch != nullptr)
        throw std::invalid_argument(
            "moe: a file-resident layer is fetched by its call, not prestaged");
    static_assert(kStageMaxExperts == 1024);
    if (args.experts <= kStageThreads)
        ballot_prestage_kernel<kStageThreads><<<1, kStageThreads, 0, stream>>>(args, slot_of);
    else if (args.experts <= 512)
        ballot_prestage_kernel<512><<<1, 512, 0, stream>>>(args, slot_of);
    else
        ballot_prestage_kernel<1024><<<1, 1024, 0, stream>>>(args, slot_of);
    CUDA_CHECK(cudaGetLastError());
    stage_copy_kernel<<<static_cast<unsigned>(std::max(1, ctas)), kStageThreads, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void launch_cpu_merge(void* mailbox, std::size_t y_offset, const unsigned* state,
                      std::uint16_t* out, int tokens, int hidden, cudaStream_t stream) {
    // Keep at most 8192 values in flight. One PCIe completion poll and
    // system fence now serve four times as many adds.
    constexpr int kBlocks = 8192 / kSumsPerBlock;
    const int count = tokens * hidden;
    const int grid        = std::clamp((count + kSumsPerBlock - 1) / kSumsPerBlock, 1, kBlocks);
    constexpr int packed_blocks = kBlocks / 4;
    if (count > packed_blocks * kSumsPerBlock && count % kSumsPerLane == 0 &&
        (reinterpret_cast<std::uintptr_t>(out) & 7U) == 0 &&
        ((reinterpret_cast<std::uintptr_t>(mailbox) + y_offset) & 15U) == 0) {
        cpu_merge_kernel<true>
            <<<packed_blocks, kMergeThreads, 0, stream>>>(mailbox, y_offset, state, out, count);
    } else {
        cpu_merge_kernel<false>
            <<<grid, kMergeThreads, 0, stream>>>(mailbox, y_offset, state, out, count);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail::moe
