// The expert offload's miss staging (MoeWeights::staging): before the expert stages of a call of
// at most kStageMaxAssignments assignments, every routed expert whose table entry lies outside the
// VRAM arena [arena_begin, arena_end) has its planes copied into a staging slot, at a copy
// kernel's full PCIe rate (the expert kernels reading mapped host memory in place reach about
// two thirds of it: RTX 3090, Qwen4 IQ3_XXS, 14 against 22 GB/s). The call's own tables then
// point each routed expert at its staging slot or, when it is held, where the cache holds it; the
// expert stages read those. The bytes are the same, so is the result.
#include "core/device.h"
#include "ops/moe/moe_internal.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace ninferno::ops::detail::moe {
namespace {

constexpr int kStageThreads = 256;

__global__ __launch_bounds__(kStageThreads) void stage_kernel(StageArgs a) {
    __shared__ int s_expert[kStageMaxAssignments]; // distinct routed experts, first-seen order
    __shared__ int s_miss[kStageMaxAssignments];   // its staging slot, or -1 when held
    __shared__ int s_count, s_misses;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        int n = 0, m = 0;
        for (int i = 0; i < a.assignments; ++i) {
            const int e = a.ids[i];
            bool seen   = false;
            for (int j = 0; j < n; ++j) seen = seen || s_expert[j] == e;
            if (seen) continue;
            const auto* p = a.tables[0][e];
            const bool held =
                p >= a.arena_begin && p < a.arena_end; // the code plane decides: a slot is whole
            s_expert[n] = e;
            s_miss[n]   = held ? -1 : m++;
            ++n;
        }
        s_count  = n;
        s_misses = m;
    }
    __syncthreads();
    const int n = s_count;
    // The call's tables (block 0): a held expert keeps its entries, a missed one its slot's.
    if (blockIdx.x == 0) {
        for (int x = tid; x < n * 6; x += blockDim.x) {
            const int i = x / 6, q = x % 6;
            const int e    = s_expert[i];
            const int bank = q / 3, plane = q % 3;
            const std::uint8_t* const* in = a.tables[bank];
            const std::uint8_t* src       = in[plane * a.experts + e];
            const std::uint8_t* dst       = src;
            if (s_miss[i] >= 0 && src != nullptr) {
                dst = a.staging + static_cast<std::size_t>(s_miss[i]) * a.slot_bytes + a.at[q];
            }
            a.out[bank][plane * a.experts + e] = dst;
        }
    }
    // The copies: every missed expert's planes, 16 bytes a thread, over the whole grid.
    const std::int64_t per   = a.chunks_per_expert;
    const std::int64_t total = per * s_misses;
    for (std::int64_t c = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + tid; c < total;
         c += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int m    = static_cast<int>(c / per);
        std::int64_t r = c - static_cast<std::int64_t>(m) * per;
        int q          = 0;
        while (r >= a.chunks[q]) {
            r -= a.chunks[q];
            ++q;
        }
        int i = 0;
        while (s_miss[i] != m) ++i;
        const int e     = s_expert[i];
        const auto* s   = a.tables[q / 3][(q % 3) * a.experts + e];
        const auto* src = reinterpret_cast<const uint4*>(s) + r;
        auto* dst       = reinterpret_cast<uint4*>(a.staging +
                                                   static_cast<std::size_t>(m) * a.slot_bytes + a.at[q]) +
                    r;
        *dst = *src;
    }
}

} // namespace

void launch_stage(const StageArgs& args, int sms, cudaStream_t stream) {
    if (args.assignments > kStageMaxAssignments) {
        throw std::invalid_argument("moe: miss staging covers at most 64 assignments");
    }
    // Enough CTAs to keep the PCIe reads in flight (a copy kernel of 2 CTAs an SM reached the
    // link's rate on an RTX 3090 and 5090).
    const unsigned grid = static_cast<unsigned>(sms > 0 ? 2 * sms : 128);
    stage_kernel<<<grid, kStageThreads, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail::moe
