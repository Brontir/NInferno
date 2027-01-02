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

// One CTA: which routed experts are held, copied (into the device cache's slot or a staging
// slot) or the CPU's; the call's tables, the device cache's tables and state, the CPU's mailbox,
// and the copy plan.
template <bool Independent, bool Admit = !Independent>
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
                int rank = 0;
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
    if (tid == 0) {
        const int n = s_count, missed = s_missed;
        int cpu = 0, m = 0, cpu_rows = 0;
        if constexpr (Independent) {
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
    if (a.fetch != nullptr) {
        __syncthreads();
        if (tid == 0) {
            auto* box   = static_cast<host_moe::FetchBox*>(a.fetch);
            const int m = plan->count;
            if (m > 0) {
                const int parts = fetch_parts(a.slot_bytes, m);
                box->layer = a.layer;
                box->count = m;
                box->parts      = parts;
                unsigned seq    = a.fetch_state[0] + 1;
                if (seq == 0) {
                    // Zero means no fetch. Discard old, potentially dormant
                    // ticket stamps before reusing a sequence number.
                    for (int i = 0; i < host_moe::kFetchTickets; ++i) box->ready[i].seq = 0;
                    seq = 1;
                }
                __threadfence_system();
                a.fetch_state[0]   = seq;
                a.fetch_state[1]   = seq;
                box->seq           = seq;
                __threadfence_system();
                // Mailboxes with only a done-word responder keep that protocol.
                plan->parts = parts > 1 && box->progressive ? parts : 1;
            } else {
                a.fetch_state[1] = 0;
            }
        }
    }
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
}// File-resident layers reserve a staging slot for every expert.
// All misses must be read. Build a set instead of a priority list.
template <int Blocks>
__global__ __launch_bounds__(256) void file_routes(StageArgs a) {
    pdl::trigger_dependents();
    __shared__ unsigned mask[8][16];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    if (lane < 16) mask[warp][lane] = 0;
    pdl::wait_for_dependencies();
    __syncthreads();
#pragma unroll 4
    for (int i = blockIdx.x * 256 + tid; i < a.assignments; i += Blocks * 256) {
        int e = a.ids[i];
        atomicOr(mask[warp] + (e >> 5), 1u << (e & 31));
    }
    __syncthreads();
    if (tid < 16) {
        unsigned seen = 0;
#pragma unroll
        for (int w = 0; w < 8; w++) seen |= mask[w][tid];
        static_cast<unsigned*>(a.plan)[blockIdx.x * 16 + tid] = seen;
    }
}

template <int Blocks>
__global__ __launch_bounds__(512) void file_requests(StageArgs a) {
    pdl::trigger_dependents();
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    static_assert(Blocks * 16 * sizeof(unsigned) <= kStagePlanBytes);
    pdl::wait_for_dependencies();
    unsigned active = 0;
#pragma unroll
    for (int i = 0; i < Blocks; i++) active |= static_cast<const unsigned*>(a.plan)[i * 16 + warp];
    bool used           = (active >> lane) & 1u;
    const auto* code    = used ? a.tables[0][tid] : nullptr;
    const bool miss     = used && !(code >= a.arena_begin && code < a.arena_end);
    const unsigned vote = __ballot_sync(0xffffffffu, miss);
    __shared__ int sizes[16];
    if (!lane) sizes[warp] = __popc(vote);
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
        int slot = __popc(vote & ((1u << lane) - 1));
#pragma unroll
        for (int i = 0; i < 15; ++i)
            if (i < warp) slot += sizes[i];
        auto* dst = miss ? a.staging + static_cast<std::size_t>(slot) * a.slot_bytes : nullptr;
        if (miss) {
            plan->dst[slot]                                         = dst;
            static_cast<host_moe::FetchBox*>(a.fetch)->expert[slot] = tid;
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
    publish_fetch(a, plan, tid);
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

__global__ void replay_queue(StageArgs a,const int* order){
    const int tid=threadIdx.x;
    auto* plan=static_cast<StagePlan*>(a.plan);
    if(tid<plan->count)static_cast<host_moe::FetchBox*>(a.fetch)->expert[tid]=order[tid];
    publish_fetch(a,plan,tid);
}
}}
#include <filesystem>
#include <span>
#include <thread>
#include <mutex>
#include <cstdio>
#ifndef _WIN32
#include <unistd.h>
#endif
namespace ninferno::models {
std::FILE* scratch;
struct ProbeInput{
    explicit ProbeInput(const std::filesystem::path&){}
    void read_exact(std::uint64_t at,std::span<std::byte> bytes){
#ifdef _WIN32
        static std::mutex m;
        std::lock_guard<std::mutex> g(m);
        _fseeki64(scratch,at,SEEK_SET);
        size_t n=fread(bytes.data(),1,bytes.size(),scratch);
#else
        auto n=pread(fileno(scratch),bytes.data(),bytes.size(),at);
#endif
        if(n!=bytes.size())throw std::runtime_error("short file read");
    }
};
struct ProbePinned{
    void *h,*d;size_t n;
    explicit ProbePinned(size_t n):n(n){CU(cudaHostAlloc(&h,n,cudaHostAllocMapped));CU(cudaHostGetDevicePointer(&d,h,0));}
    void* data() const{return h;}
    void* device() const{return d;}
    size_t size() const{return n;}
    ~ProbePinned(){cudaFreeHost(h);}
};
}
#pragma once
// The readers of the expert offload's file-resident layers (#1574; the mailbox and the call's
// side: ops/host_moe/expert_fetch.h). A leader thread spins on the mailbox's sequence word; for
// each call it splits the call's experts over the reader threads, which read each expert's planes
// from the artifact's file (positioned reads through the page cache) into the bounce slot of its
// copy index; then it writes the done word. The bounce is mapped pinned memory the copy kernel
// reads, laid out as a staging slot.


#include "ninferno/ops/moe.h"
#include "ops/host_moe/expert_fetch.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <span>
#include <vector>

namespace ninferno::models {

// Where a stretch of the artifact lies in its files (artifact::MaterializedArtifact::
// remote_pieces): artifact offset, bytes, file index, offset in that file.
struct FetchPiece {
    std::uint64_t offset      = 0;
    std::uint64_t bytes       = 0;
    std::uint32_t file        = 0;
    std::uint64_t file_offset = 0;
};

// One layer as the readers see it: where each of its planes (ops::kExpertPlanes) holds expert 0's
// bytes in the artifact (an artifact offset, FetchPiece), one expert's bytes of each, and where
// each lies in a slot, and the slot's bytes: the copy kernel reads bounce slot i at i times the
// call's own slot bytes (ops::moe_expert_slot), not the largest layer's. A pinned layer's entry is
// all zero (never fetched).
struct FetchLayer {
    std::uint64_t offset[ops::kExpertPlanes]    = {};
    std::size_t plane_bytes[ops::kExpertPlanes] = {};
    std::size_t at[ops::kExpertPlanes]          = {};
    std::size_t slot                            = 0;

    [[nodiscard]] bool remote() const noexcept {
        for (const auto b : plane_bytes) {
            if (b != 0) { return true; }
        }
        return false;
    }
};

class ExpertFetch {
public:
    // `files` and `pieces` (sorted by offset): where the artifact's remote bytes lie. `layers` by
    // the plan's layer id; `slots` bounce slots of `slot_bytes` (at least every layer's slot);
    // `threads` readers.
    ExpertFetch(std::vector<std::filesystem::path> files, std::vector<FetchPiece> pieces,
                std::vector<FetchLayer> layers, int slots, std::size_t slot_bytes, int threads);
    ~ExpertFetch();
    ExpertFetch(const ExpertFetch&)            = delete;
    ExpertFetch& operator=(const ExpertFetch&) = delete;

    [[nodiscard]] ops::host_moe::FetchBox* box() const noexcept { return box_; }

    [[nodiscard]] void* device_box() const { return box_memory_->device(); }

    [[nodiscard]] std::uint8_t* device_bounce() const {
        return static_cast<std::uint8_t*>(bounce_memory_->device());
    }

    // The artifact's bytes from `offset` on, read now.
    void read_at(std::uint64_t offset, std::span<std::byte> destination);

    // The bounce as the host writes it.
    [[nodiscard]] const std::uint8_t* bounce() const noexcept { return bounce_; }

    [[nodiscard]] const std::vector<FetchLayer>& layers() const noexcept { return layers_; }

    [[nodiscard]] int threads() const noexcept { return threads_; }

    [[nodiscard]] std::uint64_t experts_read() const noexcept { return experts_.load(); }

    [[nodiscard]] std::uint64_t bytes_read() const noexcept { return bytes_.load(); }

    // The calls answered and the nanoseconds from a call's sequence word seen to its done word
    // written (the readers' share of a file-resident call's wait).
    [[nodiscard]] std::uint64_t calls() const noexcept { return calls_.load(); }

    [[nodiscard]] std::uint64_t call_ns() const noexcept { return call_ns_.load(); }

    // One call's fetches on the calling thread (tests): the box's experts into the bounce.
    void fetch_now();

private:
    void lead();
    void work(int id);
    void read_one(int index, int part = 0, int parts = 1);
    // The artifact's bytes at `offset` into `destination`, across pieces (continuation parts).

    std::vector<FetchLayer> layers_;
    std::vector<FetchPiece> pieces_;
    int slots_                    = 0;
    std::size_t slot_bytes_       = 0;
    int threads_                  = 1;
    std::optional<ProbePinned> box_memory_, bounce_memory_;
    ops::host_moe::FetchBox* box_ = nullptr;
    std::uint8_t* bounce_         = nullptr;
    struct File;
    std::unique_ptr<File> file_;
    // A call handed to the workers: its layer and count, and the next index to take.
    std::mutex mutex_;
    std::condition_variable wake_, finished_;
    std::uint64_t generation_ = 0;
    int layer_ = 0, count_ = 0, busy_ = 0;
    int parts_              = 1;
    std::uint32_t sequence_ = 0;
    std::atomic<int> next_{0}, completed_{0};
    std::vector<std::thread> workers_;
    std::thread leader_;
    std::atomic<bool> stop_{false};
    std::atomic<std::uint64_t> experts_{0}, bytes_{0}, calls_{0}, call_ns_{0};
};

} // namespace ninferno::models




#include "core/device.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>

namespace ninferno::models {

struct ExpertFetch::File {
    explicit File(const std::vector<std::filesystem::path>& paths) {
        files.reserve(paths.size());
        for (const auto& p : paths) { files.push_back(std::make_unique<ProbeInput>(p)); }
    }

    std::vector<std::unique_ptr<ProbeInput>> files; // InputFile neither copies nor moves
};

ExpertFetch::ExpertFetch(std::vector<std::filesystem::path> files, std::vector<FetchPiece> pieces,
                         std::vector<FetchLayer> layers, int slots, std::size_t slot_bytes,
                         int threads)
    : layers_(std::move(layers)), pieces_(std::move(pieces)), slots_(slots),
      slot_bytes_(slot_bytes), threads_(std::max(1, threads)),
      file_(std::make_unique<File>(files)) {
    for (const auto& p : pieces_) {
        if (p.file >= file_->files.size()) {
            throw std::invalid_argument("expert fetch: a piece names no file");
        }
    }
    if (slots_ <= 0 || slots_ > ops::host_moe::kMaxFetches || slot_bytes_ == 0) {
        throw std::invalid_argument("expert fetch: " + std::to_string(slots_) +
                                    " bounce slots of " + std::to_string(slot_bytes_) + " bytes");
    }
    for (auto& l : layers_) {
        if (!l.remote()) { continue; }
        if (l.slot == 0) { l.slot = slot_bytes_; }
        if (l.slot > slot_bytes_) {
            throw std::invalid_argument("expert fetch: a layer's slot past the bounce's");
        }
        for (int q = 0; q < ops::kExpertPlanes; ++q) {
            if (l.plane_bytes[q] != 0 && l.at[q] + l.plane_bytes[q] > l.slot) {
                throw std::invalid_argument("expert fetch: a plane past its slot");
            }
        }
    }
    box_memory_.emplace(sizeof(ops::host_moe::FetchBox));
    std::memset(box_memory_->data(), 0, box_memory_->size());
    box_ = static_cast<ops::host_moe::FetchBox*>(box_memory_->data());
    box_->progressive = 1;
    bounce_memory_.emplace(static_cast<std::size_t>(slots_) * slot_bytes_);
    bounce_ = static_cast<std::uint8_t*>(bounce_memory_->data());
    workers_.reserve(static_cast<std::size_t>(threads_));
    for (int i = 0; i < threads_; ++i) {
        workers_.emplace_back([this, i] { work(i); });
    }
    leader_ = std::thread([this] { lead(); });
}

ExpertFetch::~ExpertFetch() {
    stop_.store(true);
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        ++generation_;
    }
    wake_.notify_all();
    if (leader_.joinable()) { leader_.join(); }
    for (auto& w : workers_) {
        if (w.joinable()) { w.join(); }
    }
}

void ExpertFetch::read_one(int index, int part, int parts) {
    const int layer = layer_;
    if (layer < 0 || static_cast<std::size_t>(layer) >= layers_.size()) {
        throw std::runtime_error("expert fetch: layer " + std::to_string(layer) + " is not known");
    }
    const FetchLayer& l = layers_[static_cast<std::size_t>(layer)];
    const int e         = box_->expert[index];
    // The layer's own slot stride (its formats' planes), as the copy kernel reads the bounce.
    std::uint8_t* slot  = bounce_ + static_cast<std::size_t>(index) * l.slot;
    const std::size_t begin = static_cast<std::size_t>(part) * ops::host_moe::kFetchRange;
    const std::size_t end   = parts == 1 ? l.slot : begin + ops::host_moe::kFetchRange;
    std::uint64_t bytes = 0;
    for (int q = 0; q < ops::kExpertPlanes; ++q) {
        const auto first = std::max(begin, l.at[q]);
        const auto last  = std::min(end, l.at[q] + l.plane_bytes[q]);
        if (first >= last) { continue; }
        auto* dst = reinterpret_cast<std::byte*>(slot + first);
        read_at(l.offset[q] + static_cast<std::uint64_t>(e) * l.plane_bytes[q] + (first - l.at[q]),
                std::span<std::byte>(dst, last - first));
        bytes += last - first;
    }
    if (part == 0) { experts_.fetch_add(1); }
    bytes_.fetch_add(bytes);
}

void ExpertFetch::read_at(std::uint64_t offset, std::span<std::byte> destination) {
    while (!destination.empty()) {
        // The last piece starting at or before `offset`.
        auto it =
            std::upper_bound(pieces_.begin(), pieces_.end(), offset,
                             [](std::uint64_t o, const FetchPiece& p) { return o < p.offset; });
        if (it == pieces_.begin()) {
            throw std::runtime_error("expert fetch: offset before the pieces");
        }
        --it;
        if (offset >= it->offset + it->bytes) {
            throw std::runtime_error("expert fetch: offset " + std::to_string(offset) +
                                     " in no piece");
        }
        const std::uint64_t in   = offset - it->offset;
        const std::uint64_t take = std::min<std::uint64_t>(it->bytes - in, destination.size());
        file_->files[it->file]->read_exact(it->file_offset + in,
                                           destination.first(static_cast<std::size_t>(take)));
        destination = destination.subspan(static_cast<std::size_t>(take));
        offset += take;
    }
}

void ExpertFetch::work(int) {
    std::uint64_t seen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [&] { return generation_ != seen; });
            seen = generation_;
            if (stop_.load()) { return; }
        }
        // A failed read is fatal: the copy kernel would read a slot the readers never filled.
        try {
            const int jobs = count_ * parts_;
            for (int i = next_.fetch_add(1); i < jobs; i = next_.fetch_add(1)) {
                read_one(i / parts_, i % parts_, parts_);
                if (parts_ > 1) {
                    const int ticket = completed_.fetch_add(1, std::memory_order_relaxed);
                    auto& ready      = box_->ready[ticket];
                    ready.index      = i;
                    std::atomic_thread_fence(std::memory_order_release);
                    ready.seq = sequence_;
                }
            }
        } catch (const std::exception& error) {
            std::fprintf(stderr, "expert fetch: %s\n", error.what());
            std::abort();
        }
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            if (--busy_ == 0) { finished_.notify_one(); }
        }
    }
}

void ExpertFetch::fetch_now() {
    layer_ = box_->layer;
    count_ = std::min(box_->count, slots_);
    for (int i = 0; i < count_; ++i) { read_one(i); }
}

// The leader: the plan publishes a call by its sequence word (after its entries); the readers'
// bytes are visible to the GPU before the done word, which the copy kernel spins on.
void ExpertFetch::lead() {
    std::uint32_t last = 0;
    while (!stop_.load(std::memory_order_relaxed)) {
        const std::uint32_t seq = box_->seq;
        if (seq == last) {
            std::this_thread::yield();
            continue;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        const auto seen = std::chrono::steady_clock::now();
        last            = seq;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            layer_ = box_->layer;
            count_ = std::min(box_->count, slots_);
            // The producer sends one part for whole-slot reads and never
            // exceeds the fixed ticket budget for a range request.
            parts_ = std::max(box_->parts, 1);
            if (parts_ > 1 && (count_ <= 0 || parts_ > ops::host_moe::kFetchTickets / count_)) {
                std::fprintf(stderr, "expert fetch: invalid range count\n");
                std::abort();
            }
            sequence_ = seq;
            completed_.store(0, std::memory_order_relaxed);
            next_.store(0);
            busy_ = threads_;
            ++generation_;
            wake_.notify_all();
            finished_.wait(lock, [&] { return busy_ == 0; });
        }
        std::atomic_thread_fence(std::memory_order_release);
        box_->done = seq;
        calls_.fetch_add(1);
        call_ns_.fetch_add(
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - seen)
                                           .count()));
    }
}

} // namespace ninferno::models
