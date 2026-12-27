#pragma once

// Exact selection on the sample and speculative sampling workspace. A zero key ranks below
// every token and pads each descending list out to 64.
#include "ops/common/sampling_workspace.h"

namespace ninferno::ops {

static_assert(kSamplerCandidateCap == 64);

// Sort one bitonic run in descending order. Lane i owns ranks i and i+32.
template <class Key>
__device__ __forceinline__ void sampling_order_run(Key& a, Key& b) {
    const int lane  = threadIdx.x & 31;
    const Key first = max(a, b);
    b               = min(a, b);
    a               = first;
#pragma unroll
    for (int delta = 16; delta; delta /= 2) {
        const Key other_a = __shfl_xor_sync(0xffffffffu, a, delta);
        const Key other_b = __shfl_xor_sync(0xffffffffu, b, delta);
        a                 = (lane & delta) ? min(a, other_a) : max(a, other_a);
        b                 = (lane & delta) ? min(b, other_b) : max(b, other_b);
    }
}

// Combine two descending lists by comparing one against the reverse of the other. The 64
// maxima are exactly the top half of that bitonic sequence, still bitonic. At each level
// consecutive warps write to a fresh region so no barrier between reading and writing is needed.
template <int Lists, class Key>
__device__ __forceinline__ void sampling_merge_lists(Key* scratch, Key& a, Key& b) {
    static_assert(Lists >= 2 && (Lists & (Lists - 1)) == 0);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int n = Lists; n > 1; n /= 2) {
        if (warp < n) {
            scratch[warp * 64 + lane]      = a;
            scratch[warp * 64 + lane + 32] = b;
        }
        __syncthreads();
        if (warp < n / 2) {
            const Key* pair = scratch + warp * 128;
            a               = max(pair[lane], pair[127 - lane]);
            b               = max(pair[32 + lane], pair[95 - lane]);
            sampling_order_run(a, b);
        }
        scratch += n * 64;
    }
}

} // namespace ninferno::ops
