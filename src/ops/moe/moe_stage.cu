// The expert offload's miss staging (MoeWeights::staging): before the expert stages of a call of
// at most kStageMaxAssignments assignments, every routed expert whose table entry lies outside the
// VRAM arena [arena_begin, arena_end) has its planes copied into a staging slot, at a copy
// kernel's full PCIe rate (the expert kernels reading mapped host memory in place reach about
// two thirds of it: RTX 3090, Qwen4 IQ3_XXS, 14 against 22 GB/s). The call's own tables then
// point each routed expert at its staging slot or, when it is held, where the cache holds it; the
// expert stages read those. The bytes are the same, so is the result.
#include "core/device.h"
#include "ops/host_moe/host_moe.h"
#include "ops/moe/moe_internal.h"

#include <cuda_bf16.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace ninferno::ops::detail::moe {
namespace {

constexpr int kStageThreads = 256;

__global__ __launch_bounds__(kStageThreads) void stage_kernel(StageArgs a) {
    __shared__ int s_expert[kStageMaxAssignments]; // distinct routed experts, first-seen order
    __shared__ int s_miss[kStageMaxAssignments];   // staging slot; -1 held; -2 the CPU's
    __shared__ int s_count, s_misses, s_cpu_entries;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        int n = 0, missed = 0;
        int rows[kStageMaxAssignments];
        for (int i = 0; i < a.assignments; ++i) {
            const int e = a.ids[i];
            int at      = -1;
            for (int j = 0; j < n; ++j) at = s_expert[j] == e ? j : at;
            if (at >= 0) {
                ++rows[at];
                continue;
            }
            const auto* p = a.tables[0][e];
            const bool held =
                p >= a.arena_begin && p < a.arena_end; // the code plane decides: a slot is whole
            s_expert[n] = e;
            s_miss[n]   = held ? -1 : 0;
            rows[n]     = 1;
            missed += held ? 0 : 1;
            ++n;
        }
        // The PCIe share of the misses, those with the most tokens first (Basalt's bus_by_rows);
        // the rest the CPU's when there is a pool.
        const int bus = a.mailbox == nullptr ? missed : (missed * a.pcie_share256) / 256;
        int m         = 0;
        for (int k = 0; k < missed; ++k) {
            int best = -1;
            for (int j = 0; j < n; ++j) {
                if (s_miss[j] == 0 && (best < 0 || rows[j] > rows[best])) best = j;
            }
            s_miss[best] = m < bus ? -100 - m++ : -2; // -100 - slot while choosing
        }
        for (int j = 0; j < n; ++j) s_miss[j] = s_miss[j] <= -100 ? -100 - s_miss[j] : s_miss[j];
        s_count       = n;
        s_misses      = m;
        if (a.stats != nullptr && blockIdx.x == 0) {
            a.stats[0] += 1;
            a.stats[1] += static_cast<unsigned long long>(n);
            a.stats[2] += static_cast<unsigned long long>(m);
            a.stats[3] += static_cast<unsigned long long>(missed - m);
        }
        s_cpu_entries = 0;
    }
    __syncthreads();
    const int n = s_count;
    // The call's tables (block 0): a held expert keeps its entries, a staged one its slot's, a
    // CPU one the zero expert's (its GPU share of the sum is zero).
    if (blockIdx.x == 0) {
        for (int x = tid; x < n * 6; x += blockDim.x) {
            const int i = x / 6, q = x % 6;
            const int e    = s_expert[i];
            const int bank = q / 3, plane = q % 3;
            const std::uint8_t* const* in = a.tables[bank];
            const std::uint8_t* src       = in[plane * a.experts + e];
            const std::uint8_t* dst       = src;
            if (src != nullptr && s_miss[i] >= 0) {
                dst = a.staging + static_cast<std::size_t>(s_miss[i]) * a.slot_bytes + a.at[q];
            } else if (src != nullptr && s_miss[i] == -2) {
                dst = a.zero;
            }
            a.out[bank][plane * a.experts + e] = dst;
        }
        // The CPU's entries and activations, then the sequence word.
        if (a.mailbox != nullptr) {
            auto* box = static_cast<host_moe::Mailbox*>(a.mailbox);
            if (tid == 0) {
                int entries = 0;
                for (int i = 0; i < a.assignments; ++i) {
                    const int e = a.ids[i];
                    int at      = 0;
                    while (s_expert[at] != e) ++at;
                    if (s_miss[at] != -2) continue;
                    box->expert[entries] = e;
                    box->token[entries]  = i / a.top_k;
                    box->weight[entries] = a.weights[i];
                    ++entries;
                }
                box->layer    = a.layer;
                box->tokens   = a.tokens;
                box->entries  = entries;
                s_cpu_entries = entries;
            }
            __syncthreads();
            if (s_cpu_entries > 0) {
                auto* x =
                    reinterpret_cast<std::uint16_t*>(static_cast<char*>(a.mailbox) + a.x_offset);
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
    // The copies: the staged experts' planes, 16 bytes a thread, over the whole grid.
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

// Waits for the pool's done word to reach this call's sequence (state[1]; 0: no CPU experts),
// then adds the pool's sums into out. Every CTA's thread 0 waits; ~10 s without an answer traps
// (a pool that died would otherwise hang the stream).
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
    const volatile float* y =
        reinterpret_cast<const volatile float*>(static_cast<const char*>(mailbox) + y_offset);
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < count; v += gridDim.x * blockDim.x) {
        const float sum = __bfloat162float(__ushort_as_bfloat16(out[v])) + y[v];
        out[v]          = __bfloat16_as_ushort(__float2bfloat16(sum));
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

void launch_cpu_merge(void* mailbox, std::size_t y_offset, const unsigned* state,
                      std::uint16_t* out, int tokens, int hidden, cudaStream_t stream) {
    const int count = tokens * hidden;
    cpu_merge_kernel<<<std::max(1, std::min(32, (count + 255) / 256)), 256, 0, stream>>>(
        mailbox, y_offset, state, out, count);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail::moe
