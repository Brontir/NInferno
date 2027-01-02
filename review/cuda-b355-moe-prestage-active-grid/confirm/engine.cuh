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

// What being routed by the cache's next call adds to an expert's heat: twice as much every
// kExpertHeatHalf assignments, for the heats of all to fall by half against it.
// An active expert publishes either its original entry or one address
// in the prestaged slot for each nonempty plane. Only totals are needed.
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
    const bool used  = tid < a.experts && active[tid] != 0;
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

template <int Threads>
__global__ __launch_bounds__(Threads) void consume_until_full(StageArgs a) {
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    __shared__ int active[Threads];
    int tid     = threadIdx.x;
    active[tid] = 0;
    __syncthreads();
    for (int i = tid; i < Threads * 32; i += Threads) atomicExch(&active[a.ids[i]], 1);
    __syncthreads();
    bool used = active[tid] != 0;
    if (__syncthreads_count(used) != a.experts) {
        for (int i = tid + Threads * 32; i < a.assignments; i += Threads)
            atomicExch(&active[a.ids[i]], 1);
        __syncthreads();
        used = active[tid] != 0;
    }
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
    const bool used  = seen != 0;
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
__global__ __launch_bounds__(256) void mark_routes16(StageArgs a) {
    pdl::trigger_dependents();
    __shared__ int active[512];
    const int tid     = threadIdx.x;
    active[tid]       = 0;
    active[tid + 256] = 0;
    pdl::wait_for_dependencies();
    __syncthreads();
#pragma unroll 4
    for (int i = blockIdx.x * 256 + tid; i < a.assignments; i += 16 * 256) {
        atomicExch(&active[a.ids[i]], 1);
    }
    __syncthreads();
    static_assert(16 + 16 * 512 <= kStagePlanBytes);
    auto* out      = static_cast<std::uint8_t*>(a.plan) + 16 + blockIdx.x * 512;
    out[tid]       = active[tid];
    out[tid + 256] = active[tid + 256];
}

__global__ __launch_bounds__(512) void consume_parallel16(StageArgs a) {
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int tid    = threadIdx.x;
    const auto* bins = static_cast<const std::uint8_t*>(a.plan) + 16;
    int seen         = 0;
#pragma unroll
    for (int b = 0; b < 16; ++b) seen |= bins[512 * b + tid];
    const bool used  = seen != 0;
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
}}
