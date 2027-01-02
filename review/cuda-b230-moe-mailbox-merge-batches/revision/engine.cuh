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

constexpr int kMergeThreads = 256;
constexpr int kSumsPerLane  = 4;
constexpr int kSumsPerBlock = kMergeThreads * kSumsPerLane;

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
    const auto* y   = reinterpret_cast<const float*>(static_cast<const char*>(mailbox) + y_offset);
    const int first = (blockIdx.x * blockDim.x + threadIdx.x) * kSumsPerLane;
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

template<bool Packed>
__global__ void packet_kernel(const void* mailbox, std::size_t y_offset, const unsigned* state,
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
        packet_kernel<true>
            <<<packed_blocks, kMergeThreads, 0, stream>>>(mailbox, y_offset, state, out, count);
    } else {
        packet_kernel<false>
            <<<grid, kMergeThreads, 0, stream>>>(mailbox, y_offset, state, out, count);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail::moe
