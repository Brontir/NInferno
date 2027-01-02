#include "models/gemma4/output_columns.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <vector>

int main() {
    using namespace ninferno::models::gemma4;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    constexpr unsigned t = 9, stride = 9 * 1024;
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::vector<unsigned> data(5 * stride);
    for (unsigned i = 0; i < data.size(); i++) data[i] = i * 137;
    unsigned* device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, data.size() * 4));
    CUDA_CHECK(
        cudaMemcpyAsync(device, data.data(), data.size() * 4, cudaMemcpyHostToDevice, stream));
    NarrowColumns p{};
    auto expected = data;
    for (int k = 0; k < 8; ++k) p.source[k] = k + 1;
    const unsigned widths[] = {1, 513, 128, 1024, 981};
    for (int j = 0; j < 5; ++j) {
        p.plane[j] = {device + j * stride, widths[j]};
        for (unsigned i = 0; i < 8 * widths[j]; ++i)
            expected[j * stride + i] = data[j * stride + i + widths[j]];
    }
    p.source[7]         = 7;
    const bool rejected = !narrow_columns(p, 5, 8, t, stream);
    p.source[7]         = 8;
    const bool ran      = narrow_columns(p, 5, 8, t, stream);
    CUDA_CHECK(
        cudaMemcpyAsync(data.data(), device, data.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(device));
    return rejected && ran && data == expected ? 0 : 1;
}
