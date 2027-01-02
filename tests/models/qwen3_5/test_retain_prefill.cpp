#include "models/qwen3_5/program/retain_prefill.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <vector>

int main() {
    using namespace ninferno::models::qwen3_5::detail;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    constexpr int h = 2051;
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    unsigned *host = nullptr, *status = nullptr;
    CUDA_CHECK(
        cudaHostAlloc(&host, 4 * sizeof(unsigned), cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostGetDevicePointer(&status, host, 0));
    std::vector<unsigned short> data(9 * h, 0x3f80);
    data[2 * h - 1]   = 0x7f80;
    data[3 * h - 1]   = 0xffff;
    data[4 * h - 1]   = 0x3a42;
    data[5 * h - 1]   = 0x7564;
    unsigned short* x = nullptr;
    CUDA_CHECK(cudaMalloc(&x, data.size() * 2));
    CUDA_CHECK(cudaMemcpyAsync(x, data.data(), data.size() * 2, cudaMemcpyHostToDevice, stream));
    host[0] = host[1] = host[2] = 0;
    host[3]                     = 16;
    Continuations c{};
    c.columns[0] = {x + 3 * h, x + 6 * h};
    c.columns[1] = {x + 4 * h, x + 5 * h};
    retain_prefill(c, 2, h, nullptr, 0, nullptr, stream);
    c.columns[2] = {x + 2 * h, x + 7 * h};
    retain_prefill(c, 3, h, x, 3, status, stream);
    CUDA_CHECK(cudaMemcpyAsync(data.data(), x, data.size() * 2, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const bool ok = !host[0] && host[1] == 1 && host[2] == 1 && host[3] == 16 &&
                    data[7 * h - 1] == 0x3a42 && data[6 * h - 1] == 0x7564 &&
                    data[8 * h - 1] == 0xffff && data[9 * h - 1] == 0x3f80;
    CUDA_CHECK(cudaFreeHost(host));
    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return ok ? 0 : 1;
}
