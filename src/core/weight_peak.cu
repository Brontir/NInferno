// The largest magnitude of a BF16 matrix (weight_peak.h).

#include "core/weight_peak.h"

#include "core/device.h"

#include <cuda_runtime.h>

#include <algorithm>

namespace ninferno {
namespace {

constexpr int kThreads = 256;

// The magnitudes of BF16 order as their bits do, up to infinity's.
__device__ __forceinline__ unsigned larger(unsigned most, unsigned bits) {
    return bits <= 0x7f80U ? max(most, bits) : most;
}

__global__ void __launch_bounds__(kThreads)
    weight_peak_kernel(const unsigned short* values, unsigned long long count, unsigned* peak) {
    // Whole words of eight values, and what is left one at a time.
    const unsigned long long words  = count / 8;
    const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * kThreads;
    const unsigned long long first =
        static_cast<unsigned long long>(blockIdx.x) * kThreads + threadIdx.x;
    unsigned most = 0U;
    for (unsigned long long i = first; i < words; i += stride) {
        const uint4 v       = reinterpret_cast<const uint4*>(values)[i];
        const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            most = larger(larger(most, w[j] & 0x7fffU), (w[j] >> 16) & 0x7fffU);
        }
    }
    if (words * 8 + first < count) most = larger(most, values[words * 8 + first] & 0x7fffU);
#pragma unroll
    for (int apart = 16; apart > 0; apart >>= 1) {
        most = max(most, __shfl_xor_sync(0xffffffffU, most, apart));
    }
    // The bits of a positive FP32 order as its value does.
    if ((threadIdx.x & 31) == 0) atomicMax(peak, most << 16);
}

} // namespace

void launch_weight_peak(const void* bf16, std::uint64_t values, float* peak, cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(peak, 0, sizeof(float), stream));
    const std::uint64_t ctas =
        std::clamp<std::uint64_t>(values / 8 / kThreads / 16, 1, std::uint64_t{1} << 14);
    weight_peak_kernel<<<static_cast<unsigned>(ctas), kThreads, 0, stream>>>(
        static_cast<const unsigned short*>(bf16), values, reinterpret_cast<unsigned*>(peak));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno
