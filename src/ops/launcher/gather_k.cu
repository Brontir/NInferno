#include "ops/launcher/gather_k.h"
#include "core/device.h"

#include <cstdint>

namespace ninferno::ops::detail {
namespace {

// Coalesced input and output packets. Only the shared tile sees the
// irregular access pattern of an activation-order permutation.
__global__ void gather_rows_kernel(const std::uint16_t* __restrict__ x,
                                   const std::int32_t* __restrict__ order, int k,
                                   std::uint16_t* __restrict__ out) {
    extern __shared__ __align__(16) std::uint16_t row[];
    const auto offset = static_cast<std::size_t>(blockIdx.x) * k;
    int4 order4[kGatherPackets];
#pragma unroll
    for (int i = 0; i < kGatherPackets; ++i) {
        const int j = (threadIdx.x + i * kGatherThreads) * 4;
        if (j < k) {
            *reinterpret_cast<uint2*>(row + j) = *reinterpret_cast<const uint2*>(x + offset + j);
            order4[i]                          = *reinterpret_cast<const int4*>(order + j);
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kGatherPackets; ++i) {
        const int j = (threadIdx.x + i * kGatherThreads) * 4;
        if (j >= k) continue;
        const auto idx = order4[i];
        uint2 packet;
        auto* values                                = reinterpret_cast<std::uint16_t*>(&packet);
        values[0]                                   = row[idx.x];
        values[1]                                   = row[idx.y];
        values[2]                                   = row[idx.z];
        values[3]                                   = row[idx.w];
        *reinterpret_cast<uint2*>(out + offset + j) = packet;
    }
}
} // namespace

void gather_k_rows_launch(const void* x, const void* order, int k, int tokens, void* out,
                          cudaStream_t stream) {
    gather_rows_kernel<<<tokens, kGatherThreads, k * sizeof(std::uint16_t), stream>>>(
        static_cast<const std::uint16_t*>(x), static_cast<const std::int32_t*>(order), k,
        static_cast<std::uint16_t*>(out));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
