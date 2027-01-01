#pragma once

// The scan of a prompt's row by chunks of 32 tokens on the tensor cores (chunked.cu, decision 443).

#include "core/tensor.h"
#include "ninferno/ops/mamba2.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninferno::ops::detail {

struct ChunkedScanArgs {
    const __nv_bfloat16* xbc;
    std::int64_t ldxbc; // elements between columns
    const __nv_bfloat16* dt;
    std::int64_t lddt;
    const float* dt_bias;
    const float* a_log;
    const float* d;
    void* states; // [N, P, H, S] of the kernel's type
    const std::int32_t* slots;
    __nv_bfloat16* y;
    int heads, groups, row_tokens, store;
    float dt_min, dt_max;
};

// A prompt's call outside the exact profile, of the geometry the kernel is built for (128 entries,
// 64 channels a head) and at least a chunk a row, on a chip with the BF16 MMA.
[[nodiscard]] bool chunked_scan_admits(const Mamba2Geometry& geometry, std::int32_t row_tokens);

void launch_chunked_scan(const ChunkedScanArgs& args, DType state, std::int32_t batch,
                         cudaStream_t stream);

} // namespace ninferno::ops::detail
