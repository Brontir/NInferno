#pragma once

#include <cstdint>

namespace ninferno::ops::detail {

// A per-row key mask over blocks of 4 keys (Qwen4 QSA, ninferno/ops/qwen4_qsa.h): row t (batch
// row * width + column) admits key k when bit (k / 4) % 32 of word t * words + k / 128 is set.
// The causal and live-column masks apply as well. Only the kernels instantiated with KeyMask read
// it; the dense attention passes an empty one.
struct CausalKeyBlockMask {
    const std::uint32_t* bits = nullptr;
    int words                 = 0;

#ifdef __CUDACC__
    __device__ __forceinline__ bool allows(std::int64_t row, int key) const {
        return (__ldg(bits + row * words + (key >> 7)) >> ((key >> 2) & 31)) & 1U;
    }
#endif
};

} // namespace ninferno::ops::detail
