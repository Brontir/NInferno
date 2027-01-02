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

constexpr int kMoeLoanLayers = 16;
// A loan needs the owner map and original bank, not the copy plan
// or an admission policy. The final layer can lend a partial prefix.
struct LoanEntry {
    const int* owner;
    const std::uint8_t** table[kExpertPlanes / 3];
    const std::uint8_t* source[kExpertPlanes];
    std::size_t stride[kExpertPlanes];
    int count, planes, experts;
};

struct LoanBatch {
    LoanEntry layers[kMoeLoanLayers];
};

inline LoanEntry loan_entry(const StageArgs& a, int count) {
    LoanEntry row{};
    row.owner   = a.cache.expert_of;
    row.count   = count;
    row.planes  = a.planes;
    row.experts = a.experts;
    for (int q = 0; q < a.planes; ++q) {
        row.source[q] = a.chunks[q] ? a.cache.bank[q] : nullptr;
        row.stride[q] = a.cache.plane[q];
        row.table[q / 3] = const_cast<const std::uint8_t**>(a.tables[q / 3]);
    }
    return row;
}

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

// One independent CTA per layer. Ownership is live device state,
// read in stream order. The descriptor only carries its address.
static_assert(sizeof(LoanBatch) <= 4096);
__global__ __launch_bounds__(kStageThreads) void lend_layers(const __grid_constant__ LoanBatch batch) {
    const LoanEntry& row = batch.layers[blockIdx.x];
    for (int slot = threadIdx.x; slot < row.count; slot += blockDim.x) {
        const int e = row.owner[slot];
        if (e < 0) continue;
#pragma unroll
        for (int q = 0; q < kExpertPlanes; ++q) {
            if (q >= row.planes) continue;
            const auto* source = row.source[q];
            const std::size_t stride = row.stride[q];
            row.table[q / 3][(q % 3) * row.experts + e] =
                source && stride ? source + static_cast<std::size_t>(e) * stride : nullptr;
        }
    }
}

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

void launch_loan_batch(const LoanBatch& layers, int count, cudaStream_t stream) {
    lend_layers<<<count, kStageThreads, 0, stream>>>(layers);
    CUDA_CHECK(cudaGetLastError());
}

}
