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

    // Bits of the Blocks blocks from key0 (a multiple of 4 * Blocks, Blocks <= 16): bit i admits
    // keys key0 + 4i .. key0 + 4i + 3.
    template <int Blocks>
    __device__ __forceinline__ unsigned blocks(std::int64_t row, int key0) const {
        static_assert(Blocks >= 1 && Blocks <= 16 && (32 % Blocks) == 0);
        return (__ldg(bits + row * words + (key0 >> 7)) >> ((key0 >> 2) & 31)) &
               ((1U << Blocks) - 1U);
    }
#endif
};

} // namespace ninferno::ops::detail
