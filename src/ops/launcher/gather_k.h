#pragma once

#include <cuda_runtime.h>

namespace ninferno::ops::detail {

// Contiguous BF16 rows, four values per packet. The caller checks the extent
// and alignments before using the bounded shared-memory tile.
inline constexpr int kGatherThreads    = 512;
inline constexpr int kGatherPackets    = 4;
inline constexpr int kGatherMaxColumns = 4 * kGatherThreads * kGatherPackets;
void gather_k_rows_launch(const void* x, const void* order, int k, int tokens, void* out,
                          cudaStream_t stream);

} // namespace ninferno::ops::detail
