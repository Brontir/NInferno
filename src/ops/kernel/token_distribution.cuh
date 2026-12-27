#pragma once

// Implements: include/ninferno/ops/token_distribution.h
// Match: contiguous BF16 [physical_rows,C], I32 / FP32 [K,C].
// Algorithm assumptions: one 256-thread CTA per column. The log-sum-exp is target_logprobs'
// single online pass. logprob_topk narrows a wide window to the K-th BF16 value in two
// histogram passes when the maximum alone does not fill the list. It collects the winners
// in shared memory and sorts them (bitonic, value descending, row ascending).

#include "ninferno/ops/token_distribution.h"
#include "ops/common/warp.cuh"

#include <cub/block/block_scan.cuh>
#include <cuda_bf16.h>
#include <math_constants.h>

#include <climits>
#include <cstdint>

namespace ninferno::ops {

inline constexpr int kTokenDistributionBlock = 256;

// The column's maximum and log-sum-exp, in every thread.
// Maximum over a block of BlockSize threads, as block_sum: `scratch` holds one float per warp,
// every thread returns the maximum, and the caller may reuse `scratch` at once.
template <int BlockSize>
__device__ __forceinline__ float token_block_max(float value, float* scratch) {
    static_assert(BlockSize % kWarpSize == 0);
    constexpr int kWarps = BlockSize / kWarpSize;
    const int lane       = threadIdx.x & (kWarpSize - 1);
    const int warp       = threadIdx.x / kWarpSize;
    value                = warp_max(value);
    if (lane == 0) { scratch[warp] = value; }
    __syncthreads();
    float maximum = scratch[0];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) { maximum = fmaxf(maximum, scratch[w]); }
    __syncthreads();
    return maximum;
}

template <int BlockSize>
__device__ __forceinline__ void token_column_lse(const __nv_bfloat16* column,
                                                 std::int32_t valid_rows, float* scratch,
                                                 float& maximum, float& lse) {
    float local_max = -CUDART_INF_F;
    float local_sum = 0.0f;
    for (std::int32_t row = static_cast<std::int32_t>(threadIdx.x); row < valid_rows;
         row += BlockSize) {
        const float value   = __bfloat162float(column[row]);
        const float new_max = fmaxf(local_max, value);
        if (new_max > local_max) { local_sum *= expf(local_max - new_max); }
        local_max = new_max;
        local_sum += expf(value - local_max);
    }
    // The kernel's scratch, not target_logprobs_block_max's function-local shared memory: a
    // function's static __shared__ puts an -rdc -lineinfo object's shared variables in one
    // .nv_debug.shared section, and nvlink charged these kernels with another object's 48 KiB
    // (sm_89 beside fp8_attn_input_a8.cu: "uses too much shared data").
    maximum = token_block_max<BlockSize>(local_max, scratch);
    local_sum *= expf(local_max - maximum);
    lse = maximum + logf(block_sum<BlockSize>(local_sum, scratch));
}

// Ordered keys for finite BF16 logits. Signed zeros share the same cutoff.
__device__ __forceinline__ unsigned bf16_order_key(__nv_bfloat16 value) {
    const unsigned bits = __bfloat16_as_ushort(value);
    if ((bits & 0x7fffU) == 0) return 0x8000U;
    return (bits & 0x8000U) != 0 ? (~bits & 0xffffU) : (bits | 0x8000U);
}

template <int BlockSize>
__launch_bounds__(BlockSize) __global__
    void logprob_topk_kernel(const __nv_bfloat16* logits, std::int32_t valid_rows,
                             std::int32_t physical_rows, std::int32_t k, std::int32_t* ids,
                             float* logprobs) {
    constexpr int kCap = kTokenTopkCandidates;
    static_assert((kCap & (kCap - 1)) == 0);
    __shared__ float s_value[kCap];
    __shared__ std::int32_t s_id[kCap];
    __shared__ float scratch[BlockSize / kWarpSize];
    __shared__ int s_count;
    const int tid               = static_cast<int>(threadIdx.x);
    const std::int64_t column   = blockIdx.x;
    const __nv_bfloat16* values = logits + column * physical_rows;

    float maximum = 0.0f, lse = 0.0f;
    token_column_lse<BlockSize>(values, valid_rows, scratch, maximum, lse);

    const float threshold = maximum - kTokenTopkWindow;
    float window          = 0.0f;
    for (int row = tid; row < valid_rows; row += BlockSize) {
        window += __bfloat162float(values[row]) >= threshold ? 1.0f : 0.0f;
    }
    const bool crowded = block_sum<BlockSize>(window, scratch) > static_cast<float>(kCap);
    for (int i = tid; i < kCap; i += BlockSize) {
        s_value[i] = -CUDART_INF_F;
        s_id[i]    = INT_MAX;
    }
    if (tid == 0) s_count = 0;
    __syncthreads();
    // On a wide window try just the maxima first. If they fill K there is no
    // reason to compute the cutoff. Otherwise the final gather overwrites them all.
    const auto gather = [&](float cutoff) {
#pragma unroll 8
        for (std::int32_t row = tid; row < valid_rows; row += BlockSize) {
            const float value = __bfloat162float(values[row]);
            if (value >= cutoff) {
                const int slot = atomicAdd(&s_count, 1);
                if (slot < kCap) {
                    s_value[slot] = value;
                    s_id[slot]    = row;
                }
            }
        }
    };
    gather(crowded ? maximum : threshold);
    __syncthreads();
    if (crowded && s_count < k) {
        // Count each byte of the ordered BF16 key in turn. Only a digit containing
        // the K-th key proceeds to the next pass.
        static_assert(BlockSize == 256);
        using Scan = cub::BlockScan<int, BlockSize>;
        __shared__ typename Scan::TempStorage scan;
        __shared__ int hist[256];
        __shared__ unsigned prefix;
        __shared__ int needed, size;
        if (tid == 0) {
            prefix = 0;
            needed = k;
        }
#pragma unroll
        for (int shift = 8; shift >= 0; shift -= 8) {
            hist[tid] = 0;
            __syncthreads();
            const unsigned high = prefix;
#pragma unroll 4
            for (int row = tid; row < valid_rows; row += BlockSize) {
                const unsigned key = bf16_order_key(values[row]);
                if (shift == 8 || (key & 0xff00u) == high) {
                    atomicAdd(&hist[(key >> shift) & 255], 1);
                }
            }
            __syncthreads();
            const int digit     = 255 - tid;
            const int count     = hist[digit];
            const int remaining = needed;
            int before;
            Scan(scan).ExclusiveSum(count, before);
            __syncthreads();
            if (before < remaining && remaining <= before + count) {
                prefix = high | (digit << shift);
                needed = remaining - before;
                size   = count;
            }
            __syncthreads();
        }
        // The final bin has size entries tied at the cutoff and k-needed winners
        // above it. Keep the latter first if the combined set overflows the buffer.
        const bool truncating = size > kCap - (k - needed);
        const unsigned bits   = (prefix & 0x8000U) ? (prefix ^ 0x8000U) : (~prefix & 0xffffU);
        const float cutoff    = __uint_as_float(bits << 16);
        if (tid == 0) s_count = 0;
        __syncthreads();
        if (truncating) { // uniform: the rows above the tie, fewer than K
            for (std::int32_t row = tid; row < valid_rows; row += BlockSize) {
                if (__bfloat162float(values[row]) > cutoff) {
                    const int slot = atomicAdd(&s_count, 1);
                    s_value[slot]  = __bfloat162float(values[row]);
                    s_id[slot]     = row;
                }
            }
            __syncthreads();
            // With leaders, even <=1024 tied rows can exceed the remaining capacity. Keep
            // earlier ids first. A warp scans consecutive rows until all K ranks are known.
            if (tid < kWarpSize) {
                int taken = s_count;
                __syncwarp();
                for (unsigned base = 0; base < static_cast<unsigned>(valid_rows) && taken < k;
                     base += kWarpSize) {
                    const int row   = base + tid;
                    const bool keep = row < valid_rows && __bfloat162float(values[row]) == cutoff;
                    const unsigned mask = __ballot_sync(0xffffffffu, keep);
                    const int slot      = taken + __popc(mask & ((1u << tid) - 1u));
                    if (keep && slot < k) {
                        s_value[slot] = __bfloat162float(values[row]);
                        s_id[slot]    = row;
                    }
                    taken += __popc(mask);
                }
                if (tid == 0) s_count = k;
            }
        } else {
            gather(cutoff);
        }
    }
    __syncthreads();

    // Bitonic sort: slot i before slot j when its value is larger, or equal with a lower row.
    const auto before = [&](int a, int b) {
        return s_value[a] > s_value[b] || (s_value[a] == s_value[b] && s_id[a] < s_id[b]);
    };
    // Only the occupied prefix can win. Round it up for the bitonic network. The
    // other slots were initialized to the same invalid row and need not be visited.
    const unsigned live = min(s_count, kCap);
    const int limit     = live <= 1 ? 1 : 1 << (32 - __clz(live - 1));
    for (int size = 2; size <= limit; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < limit; i += BlockSize) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool forward = (i & size) == 0;
                    if (forward ? before(j, i) : before(i, j)) {
                        const float v = s_value[i];
                        s_value[i]    = s_value[j];
                        s_value[j]    = v;
                        const int id  = s_id[i];
                        s_id[i]       = s_id[j];
                        s_id[j]       = id;
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < k; i += BlockSize) {
        const bool listed        = s_id[i] != INT_MAX;
        ids[column * k + i]      = listed ? s_id[i] : -1;
        logprobs[column * k + i] = listed ? s_value[i] - lse : -CUDART_INF_F;
    }
}

template <int BlockSize>
__launch_bounds__(BlockSize) __global__
    void gather_logprobs_kernel(const __nv_bfloat16* logits, std::int32_t valid_rows,
                                std::int32_t physical_rows, std::int32_t k, const std::int32_t* ids,
                                float* out) {
    __shared__ float scratch[BlockSize / kWarpSize];
    const std::int64_t column   = blockIdx.x;
    const __nv_bfloat16* values = logits + column * physical_rows;
    float maximum = 0.0f, lse = 0.0f;
    token_column_lse<BlockSize>(values, valid_rows, scratch, maximum, lse);
    for (int i = static_cast<int>(threadIdx.x); i < k; i += BlockSize) {
        const std::int32_t id = ids[column * k + i];
        out[column * k + i] =
            id >= 0 && id < valid_rows ? __bfloat162float(values[id]) - lse : -CUDART_INF_F;
    }
}

} // namespace ninferno::ops
