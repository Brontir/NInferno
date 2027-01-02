#include "models/qwen3_5/program/joint_inputs.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <vector>

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    using namespace ninferno::models::qwen3_5::execution;
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (int n : {33, 768, 769}) {
        std::vector<int> data(n * 3 + 4, -1), expected = data, ids;
        for (int i = 0; i < n; ++i) {
            ids.push_back(30 + i);
            expected[i]         = ids.back();
            expected[n + i]     = i < 3 ? i + 35 : i - 3;
            expected[2 * n + i] = expected[n + i] + (i < 3 ? -15 : 6);
        }
        expected[3 * n]     = 4;
        expected[3 * n + 1] = 7;
        expected[3 * n + 2] = 13;
        expected[3 * n + 3] = 0;
        int* device         = nullptr;
        auto bytes          = data.size() * sizeof(int);
        CUDA_CHECK(cudaMalloc(&device, bytes));
        const PromptStart rows[] = {{0, 3, 35, -15, 4, 13}, {3, n, 0, 6, 7, 0}};
        upload_joint_inputs(ids, rows, device, device + n, device + 2 * n, device + 3 * n,
                            device + 3 * n + 2, stream);
        CUDA_CHECK(cudaMemcpyAsync(data.data(), device, bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(device));
        if (data != expected) return 1;
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}
