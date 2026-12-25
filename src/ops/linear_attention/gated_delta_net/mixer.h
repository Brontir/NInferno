#pragma once

// The shape of gdn_mix_record_kernel's grid (mixer.cuh): what the kernel and its launch share.

#include <cuda_runtime.h>

namespace ninferno::ops::detail::gated_delta_net::mixer {

inline constexpr int kMostHeads  = 127; // of values: a counter each and row on the arena's page
inline constexpr int kVector     = 128; // columns and rows of a head's state
inline constexpr int kWarps      = 4;
inline constexpr int kThreads    = 32 * kWarps;
inline constexpr int kRows       = 4 * kWarps;      // of a head's state in a CTA
inline constexpr int kTiles      = kVector / kRows; // CTAs a value head
inline constexpr int kNormTokens = 4;               // a warp norms at a time

// The most tokens of a sequence: a copy verified alone is long.
__host__ __device__ constexpr int most_tokens(int batch) { return batch == 1 ? 64 : 16; }

// The CTAs that convolve queries and keys, a vector a warp.
__host__ __device__ constexpr int convolvers(int qk_heads, int width, int batch) {
    return (2 * qk_heads * width * batch + kWarps - 1) / kWarps;
}

// Shared memory of a CTA that runs the recurrence, bytes a token: its query and key as its lanes
// read them, four scalars, a value for each of its rows.
inline constexpr int kStageBytes = 2 * kVector * 2 + 16 + kRows * 2;

} // namespace ninferno::ops::detail::gated_delta_net::mixer
