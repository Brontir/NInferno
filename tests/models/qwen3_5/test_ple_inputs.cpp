#include "models/qwen3_5/program/ple_inputs.h"

#include "core/device.h"

#include <cuda_runtime.h>

#include <vector>

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (int n : {1, 257, 4096})
        for (int ng : {2, 3})
            for (int base : {0, 1, 123}) {
                std::vector<int> ids(n + base);
                for (int i = 0; i < base + n; ++i) ids[i] = 31 * i + 5;
                std::vector<int> host(ng * n + 2, -1), want = host;
                for (int t = 0; t < n; t++)
                    for (int j = 0; j < ng; j++)
                        if (t + base >= j) want[t * ng + j] = ids[t + base - j];
                want[n * ng]     = 4;
                want[n * ng + 1] = n;
                int* device      = nullptr;
                const auto bytes = host.size() * sizeof(int);
                CUDA_CHECK(cudaMalloc(&device, bytes + n * sizeof(int)));
                auto* tokens = device + host.size();
                CUDA_CHECK(cudaMemcpyAsync(tokens, ids.data() + base, n * sizeof(int),
                                           cudaMemcpyHostToDevice, stream));
                ninferno::models::qwen3_5::execution::launch_ple_inputs(
                    tokens, n, ng, base ? ids[base - 1] : -1, base > 1 ? ids[base - 2] : -1, 4,
                    device, device + n * ng, device + n * ng + 1, stream);
                CUDA_CHECK(
                    cudaMemcpyAsync(host.data(), device, bytes, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaFree(device));
                if (host != want) return 1;
            }
    CUDA_CHECK(cudaStreamDestroy(stream));
}
