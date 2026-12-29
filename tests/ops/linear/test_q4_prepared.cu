#include "ops/linear/q4/q4_a16_sliced_k_mma.cuh"

#include <cuda_runtime.h>

#include <cstdio>

namespace {

using namespace ninferno::ops;
using namespace ninferno::ops::detail;

// Small signed integers are exact in both formats. Build the expected pair from
// the signed integers, without using the packed decoder or its constants.
__device__ unsigned expected_pair(int x, int y) {
    if constexpr (NINFERNO_SM75_MMA) {
        const auto v = __floats2half2_rn(static_cast<float>(x), static_cast<float>(y));
        return *reinterpret_cast<const unsigned*>(&v);
    } else {
        const auto v = __floats2bfloat162_rn(static_cast<float>(x), static_cast<float>(y));
        return *reinterpret_cast<const unsigned*>(&v);
    }
}

__global__ void compare_packets(unsigned* failures) {
    const unsigned pair = blockDim.x * blockIdx.x + threadIdx.x;
    // Exercise every possible pair of packed bytes, with different neighbors in
    // the other half. Every byte value occurs in each of the four positions.
    const unsigned word = pair | ((pair ^ 0xa55au) << 16);
    unsigned original[4], actual[4];
    Q4MmaDecodeAtom::decode_eight(word, original);
    q4_sliced_k_prepare_a(word, actual);
    for (int i = 0; i < 4; ++i) {
        const auto code = [](unsigned nibble) {
            const int v = static_cast<int>(nibble & 15u);
            return v < 8 ? v : v - 16;
        };
        const unsigned byte = word >> (8 * i);
        const auto expected = expected_pair(code(byte), code(byte >> 4));
        if (actual[i] != expected || mma_a_bf16(original[i]) != expected) atomicAdd(failures, 1u);
    }
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) {
        std::puts("SKIP: no CUDA device");
        return 0;
    }
    unsigned* mismatches = nullptr;
    if (cudaMalloc(&mismatches, sizeof(unsigned)) != cudaSuccess) return 1;
    cudaStream_t stream{};
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        cudaFree(mismatches);
        return 1;
    }
    unsigned count = 0;
    bool success   = cudaMemsetAsync(mismatches, 0, sizeof(unsigned), stream) == cudaSuccess;
    if (success) {
        compare_packets<<<256, 256, 0, stream>>>(mismatches);
        success = cudaGetLastError() == cudaSuccess &&
                  cudaMemcpyAsync(&count, mismatches, sizeof(unsigned), cudaMemcpyDeviceToHost,
                                  stream) == cudaSuccess;
    }
    success = cudaStreamSynchronize(stream) == cudaSuccess && success;
    cudaStreamDestroy(stream);
    cudaFree(mismatches);
    if (!success || count) {
        std::printf("FAIL: Q4 prepared A, %u mismatches, launch and copy %s\n", count,
                    success ? "ok" : "failed");
        return 1;
    }
    std::puts("PASS: Q4 prepared A equals the original decode and conversion for all 65536 pairs");
    return 0;
}
