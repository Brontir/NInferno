#include "models/qwen3_5/program/mtp_final.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <array>
#include <vector>

int main() {
    using namespace ninferno::models::qwen3_5::execution;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    constexpr int H = 513;
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::vector<unsigned short> data(4 * H + 3, 0xbaad);
    for (int i = 0; i < 2 * H; i++) data[i] = static_cast<unsigned short>(i * 139);
    unsigned short* x = nullptr;
    int* pos          = nullptr;
    std::array<int, 16> rope{0, 27, 83, 4, -10, 903, 2, 35, 8000, -12, -12, -12, 1, 2, 3, 4};
    CUDA_CHECK(cudaMalloc(&x, data.size() * 2));
    CUDA_CHECK(cudaMalloc(&pos, sizeof(rope)));
    CUDA_CHECK(cudaMemcpyAsync(x, data.data(), data.size() * 2, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(pos, rope.data(), sizeof(rope), cudaMemcpyHostToDevice, stream));
    gather_mtp_tail(x, x + H, H, pos, 3, x + 2 * H + 1, x + 3 * H + 1, pos + 9, stream);
    CUDA_CHECK(cudaMemcpyAsync(data.data(), x, data.size() * 2, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(rope.data(), pos, sizeof(rope), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(pos));
    CUDA_CHECK(cudaStreamDestroy(stream));
    for (int i = 0; i < 2 * H; i++)
        if (data[2 * H + 1 + i] != static_cast<unsigned short>(i * 139)) return 1;
    return data[2 * H] == 0xbaad && data[4 * H + 1] == 0xbaad && rope[9] == 83 && rope[10] == 903 &&
                   rope[11] == 8000 && rope[12] == 1
               ? 0
               : 1;
}
