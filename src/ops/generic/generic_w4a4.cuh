#pragma once

// Generic NVFP4 W4A4: NVFP4 weights of any [N,K] (K % 64 == 0, as the layout requires) against
// activations quantized to NVFP4, on the tile the registered shapes run (nvfp4_a4_tma.cuh). Each
// output is one sum over K in order at either depth of the tile, so a token's bytes do not depend
// on the call's T.

#include "ops/common/memory.cuh"
#include "ops/generic/generic_gemm.cuh"
#include "ops/generic/generic_tile_finish.cuh"
#include "ops/linear/nvfp4/nvfp4_a4_tma.cuh"
#include "ops/linear_swiglu/token_major_mma_epilogue.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <type_traits>

namespace ninferno::ops::detail::generic {

// A row's divisor over the activation's.
struct Nvfp4RowScale {
    float inv_in;

    __device__ __forceinline__ float operator()(const GemmArgs& a, int row) const {
        return Nvfp4Decoder::row_scale(a, row) * inv_in;
    }
};

template <Epilogue E>
using W4a4TileFinish = TileFinish<E, Nvfp4RowScale>;

} // namespace ninferno::ops::detail::generic
