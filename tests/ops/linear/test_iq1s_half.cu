#include "ops/generic/generic_gemm.cuh"

#include <cuda_runtime.h>

#include <cstdio>

namespace {

using namespace ninferno::ops;
using namespace ninferno::ops::detail;
using namespace ninferno::ops::detail::generic;

// Four lanes cover each grid index and signed delta: the decoder's words against the values of the
// grid as FP16, and as BF16 those that it makes off Turing (kF16Operands).
__global__ void oracle(unsigned* errors) {
    GgmlIq1SDecoder::stage();
    __syncthreads();
    const unsigned i     = (blockIdx.x * blockDim.x + threadIdx.x) >> 2;
    const unsigned index = i & 2047, neg = (i >> 11) & 1U;
    const unsigned qs   = (index & 255U) * 0x01010101U;
    const unsigned high = ((index >> 8) * 0x249U | (neg << 15)) * 0x10001U;
    GgmlIq1SDecoder::Run r{make_uint2(qs, qs), make_uint2(high, high), 0};
    for (int j = 0; j < 8; ++j) {
        unsigned x, y, v, w;
        GgmlIq1SDecoder::pair(r, j, x, y);
        iq1_words<true>(ggml_iq::kIq1sGrid[index] >> (16 * (threadIdx.x & 1u)), neg != 0, v, w);
        // Independently reconstruct the four half words from the grid.
        const unsigned grid  = ggml_iq::kIq1sGrid[index] >> (16 * (threadIdx.x & 1u));
        const auto half_word = [&](unsigned pos) {
            const int trit = static_cast<int>((grid >> (4 * pos)) & 15u) - 1;
            return static_cast<unsigned>(
                __half_as_ushort(__float2half_rn(float(trit) + (neg ? -0.125f : 0.125f))));
        };
        const unsigned first  = half_word(0) | (half_word(1) << 16);
        const unsigned second = half_word(2) | (half_word(3) << 16);
        if (first != v || second != w || (GgmlIq1SDecoder::kF16 && (x != v || y != w)))
            atomicAdd(errors, 1U);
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
        oracle<<<64, 256, 0, stream>>>(mismatches);
        success = cudaGetLastError() == cudaSuccess &&
                  cudaMemcpyAsync(&count, mismatches, sizeof(unsigned), cudaMemcpyDeviceToHost,
                                  stream) == cudaSuccess;
    }
    success = cudaStreamSynchronize(stream) == cudaSuccess && success;
    cudaStreamDestroy(stream);
    cudaFree(mismatches);
    if (!success || count) {
        std::printf("FAIL: IQ1_S half packet, %u mismatches, launch and copy %s\n", count,
                    success ? "ok" : "failed");
        return 1;
    }
    std::puts("PASS: IQ1_S half packet exact for all 2048 entries, both deltas and all slots");
    return 0;
}
