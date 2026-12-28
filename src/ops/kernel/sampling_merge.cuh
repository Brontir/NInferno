#pragma once

// Exact selection on the sample and speculative sampling workspace. A zero key ranks below
// every token and pads the descending list to 32 or 64 entries.
#include "ops/common/sampling_workspace.h"

namespace ninferno::ops {

static_assert(kSamplerCandidateCap == 64);

// Sort one bitonic run in descending order. Lane i owns rank i, and also i+32 for a wide list.
template <int Width = 64, class Key>
__device__ __forceinline__ void sampling_order_run(Key& a, Key& b) {
    const int lane  = threadIdx.x & 31;
    static_assert(Width == 32 || Width == 64);
    if constexpr (Width == 64) {
        const Key first = max(a, b);
        b               = min(a, b);
        a               = first;
    }
#pragma unroll
    for (int delta = 16; delta; delta /= 2) {
        const Key other_a = __shfl_xor_sync(0xffffffffu, a, delta);
        if constexpr (Width == 64) {
            const Key other_b = __shfl_xor_sync(0xffffffffu, b, delta);
            a                 = (lane & delta) ? min(a, other_a) : max(a, other_a);
            b                 = (lane & delta) ? min(b, other_b) : max(b, other_b);
        } else {
            a = (lane & delta) ? min(a, other_a) : max(a, other_a);
        }
    }
}

// Combine two descending lists by comparing one against the reverse of the other. The
// maxima are exactly the top half of that bitonic sequence, still bitonic. At each level
// consecutive warps write to a fresh region so no barrier between reading and writing is needed.
template <int Lists, int Width = 64, class Key>
__device__ __forceinline__ void sampling_merge_lists(Key* scratch, Key& a, Key& b) {
    static_assert(Lists >= 2 && (Lists & (Lists - 1)) == 0);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int n = Lists; n > 1; n /= 2) {
        if (warp < n) {
            scratch[warp * Width + lane] = a;
            if constexpr (Width == 64) scratch[warp * Width + lane + 32] = b;
        }
        __syncthreads();
        if (warp < n / 2) {
            const Key* pair = scratch + warp * (2 * Width);
            a               = max(pair[lane], pair[2 * Width - 1 - lane]);
            if constexpr (Width == 64) b = max(pair[32 + lane], pair[95 - lane]);
            sampling_order_run<Width>(a, b);
        }
        scratch += n * Width;
    }
}

} // namespace ninferno::ops
