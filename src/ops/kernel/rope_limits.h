#pragma once

#include <cstdint>

// Host-visible limits shared by the rope wrapper and its CUDA kernels. Kept out of rope.cuh so
// the wrapper does not have to be compiled by nvcc to learn one bound.

namespace ninferno::ops {

// Coefficient cache width of the generic kernel, in rotated pairs (half the rotated width).
inline constexpr int kRopeMaxHalf = 128;

// One warp per head, one eight-warp CTA per tile. The generic launch
// already serves four heads in one pass. Split only if all tiles fit
// four CTAs (1024 threads) per SM and the CUDA grid's y limit.
inline constexpr int kRopeTileHeads = 8;

constexpr int rope_r64_tiles(int rotary_dim, int query_heads, int key_heads, int tokens, int sms) {
    const auto heads = std::int64_t(query_heads) + key_heads;
    const auto tiles = (heads + kRopeTileHeads - 1) / kRopeTileHeads;
    return rotary_dim == 64 && heads > 4 && tiles <= 65535 && tiles * tokens <= 4LL * sms
               ? static_cast<int>(tiles)
               : 0;
}

} // namespace ninferno::ops
