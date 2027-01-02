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
            for (int v = tid; v < a.tokens * a.hidden; v += blockDim.x) x[v] = a.x[v];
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

template <bool Independent, bool Admit = !Independent>
__global__ __launch_bounds__(kStageThreads) void publish_plan_kernel(StageArgs a) {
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
    if constexpr (Independent) {
        if (n >= 2 * 32 && a.fetch == nullptr && a.prestage_slot_of == nullptr && a.out[0] &&
            a.out[1] && (a.planes == 6 || a.out[2])) {
            for (int j = tid; j < n; j += kStageThreads) {
                const int e    = s_expert[j];
                const int rank = s_miss[j];
                auto* slot     = rank >= 0 ? s_dst[j] : nullptr;
                if (rank >= 0) plan->dst[rank] = slot;
#pragma unroll
                for (int q = 0; q < kExpertPlanes; ++q) {
                    if (q >= a.planes) continue;
                    const int at      = (q % 3) * a.experts + e;
                    const auto* entry = a.tables[q / 3][at];
                    if (rank >= 0) {
                        const auto* src    = bank_plane(a, q, e);
                        plan->src[rank][q] = src;
                        entry              = src ? slot + a.at[q] : nullptr;
                    }
                    a.out[q / 3][at] = entry;
                }
            }
            return;
        }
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
            for (int v = tid; v < a.tokens * a.hidden; v += blockDim.x) x[v] = a.x[v];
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

template <bool Independent, bool Admit = !Independent>
__global__ __launch_bounds__(kStageThreads) void rank_plan_kernel(StageArgs a) {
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
        if constexpr (Independent) {
            static_assert(kStageMaxExperts % 16 == 0);
            if (tid < ((-n) & 15)) order[n + tid] = 0;
        }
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
        // No admission or CPU split. A miss can publish its own destination:
        // higher assignment count first, breaking ties by the increasing expert id of
        // the compact list. Non-misses have zero priority and consume no slot.
        for (int j = tid; j < s_count; j += kStageThreads) {
            const int count = order[j];
            if (!count) continue;
            // Compare whole tiles before this expert with >= and those after it
            // with >. Inactive experts have count zero, so padding cannot win.
            constexpr int tile = 16;
            int rank = 0;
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
            for (int v = tid; v < a.tokens * a.hidden; v += blockDim.x) x[v] = a.x[v];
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

template <bool Independent, bool Admit = !Independent>
__global__ __launch_bounds__(kStageThreads) void both_plan_kernel(StageArgs a) {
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
        if constexpr (Independent) {
            static_assert(kStageMaxExperts % 16 == 0);
            if (tid < ((-n) & 15)) order[n + tid] = 0;
        }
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
        // No admission or CPU split. A miss can publish its own destination:
        // higher assignment count first, breaking ties by the increasing expert id of
        // the compact list. Non-misses have zero priority and consume no slot.
        for (int j = tid; j < s_count; j += kStageThreads) {
            const int count = order[j];
            if (!count) continue;
            // Compare whole tiles before this expert with >= and those after it
            // with >. Inactive experts have count zero, so padding cannot win.
            constexpr int tile = 16;
            int rank = 0;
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
    if constexpr (Independent) {
        if (n >= 2 * 32 && a.fetch == nullptr && a.prestage_slot_of == nullptr && a.out[0] &&
            a.out[1] && (a.planes == 6 || a.out[2])) {
            for (int j = tid; j < n; j += kStageThreads) {
                const int e    = s_expert[j];
                const int rank = s_miss[j];
                auto* slot     = rank >= 0 ? s_dst[j] : nullptr;
                if (rank >= 0) plan->dst[rank] = slot;
#pragma unroll
                for (int q = 0; q < kExpertPlanes; ++q) {
                    if (q >= a.planes) continue;
                    const int at      = (q % 3) * a.experts + e;
                    const auto* entry = a.tables[q / 3][at];
                    if (rank >= 0) {
                        const auto* src    = bank_plane(a, q, e);
                        plan->src[rank][q] = src;
                        entry              = src ? slot + a.at[q] : nullptr;
                    }
                    a.out[q / 3][at] = entry;
                }
            }
            return;
        }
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
            for (int v = tid; v < a.tokens * a.hidden; v += blockDim.x) x[v] = a.x[v];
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


} }
