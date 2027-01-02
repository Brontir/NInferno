#include "core/device.h"
#include <cuda_bf16.h>
namespace ninferno::ops::detail::moe {
// Widen to the expert bank's K without a separate tail memset.
// Each input and output row has a multiple of eight BF16 values.
constexpr int kPadThreads = 128;
__global__ void pad_expert_rows(const uint4* src, int width, int stride, int rows, uint4* dst) {
    const int col = blockIdx.x * kPadThreads + threadIdx.x;
    if (col >= stride) return;
    for (std::int64_t r = blockIdx.y; r < rows; r += gridDim.y)
        dst[r * stride + col] = col < width ? src[r * width + col] : make_uint4(0, 0, 0, 0);
}

void launch_padded_input(const void* x, int live, int k, int rows, void* out, cudaStream_t stream) {
    const auto bits = reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(out);
    // A copy engine can stream beyond L2. Keep the two original operations
    // when the combined input and output do not fit or cache size is unknown.
    const std::uint64_t bytes_per_row = (std::uint64_t(live) + k) * sizeof(std::uint16_t);
    if (bytes_per_row * rows <= device_class().l2_bytes && bits % 16 == 0 && live % 8 == 0 &&
        k % 8 == 0) {
        const dim3 grid(((k / 8) + kPadThreads - 1) / kPadThreads, std::min(rows, 65535));
        pad_expert_rows<<<grid, kPadThreads, 0, stream>>>(static_cast<const uint4*>(x), live / 8,
                                                          k / 8, rows, static_cast<uint4*>(out));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const auto pitch = sizeof(std::uint16_t) * static_cast<std::size_t>(k);
    const auto bytes = sizeof(std::uint16_t) * static_cast<std::size_t>(live);
    CUDA_CHECK(
        cudaMemcpy2DAsync(out, pitch, x, bytes, bytes, rows, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(
        cudaMemset2DAsync(static_cast<char*>(out) + bytes, pitch, 0, pitch - bytes, rows, stream));
}
}
