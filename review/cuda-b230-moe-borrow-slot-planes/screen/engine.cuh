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

} }
