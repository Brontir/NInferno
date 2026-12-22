#include "ops/linear/sm_hold.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <thread>

namespace ninferno::test {
namespace {

extern __shared__ int held[];

// A CTA says that it runs and stays until the host's release, a minute at most.
__global__ __launch_bounds__(32) void sm_hold_kernel(volatile int* words) {
    if (threadIdx.x == 0) {
        held[0]                = 1; // the shared memory is the CTA's
        words[1 + blockIdx.x]  = 1;
        const long long start  = clock64();
        const long long minute = 60LL * 2'000'000'000LL;
        while (words[0] == 0 && clock64() - start < minute) __nanosleep(1000);
    }
    __syncthreads();
}

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("SmHold: ") + what + ": " + cudaGetErrorString(error));
    }
}

} // namespace

SmHold::SmHold(int free) {
    int device = 0;
    cudaDeviceProp board{};
    check(cudaGetDevice(&device), "device");
    check(cudaGetDeviceProperties(&board, device), "properties");
    const std::size_t shared = board.sharedMemPerBlockOptin;
    // The CTAs of that size an SM holds (two on the data center boards).
    const int an_sm = static_cast<int>(board.sharedMemPerMultiprocessor / (shared + 1024));
    const int ctas  = (board.multiProcessorCount - free) * (an_sm > 1 ? an_sm : 1);
    if (ctas < 1) return;
    check(cudaFuncSetAttribute(sm_hold_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(shared)),
          "shared memory");
    check(cudaHostAlloc(&words_, static_cast<std::size_t>(1 + ctas) * sizeof(int),
                        cudaHostAllocMapped),
          "pinned words");
    for (int i = 0; i <= ctas; ++i) const_cast<volatile int*>(words_)[i] = 0;
    // Not a blocking stream: the default stream would wait for it.
    check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream");
    cudaLaunchConfig_t config{};
    config.gridDim          = dim3(static_cast<unsigned>(ctas));
    config.blockDim         = dim3(32);
    config.dynamicSmemBytes = shared;
    config.stream           = stream_;
    check(cudaLaunchKernelEx(&config, sm_hold_kernel, static_cast<volatile int*>(words_)),
          "launch");
    for (int i = 1; i <= ctas; ++i) {
        while (const_cast<volatile int*>(words_)[i] == 0) std::this_thread::yield();
    }
}

SmHold::~SmHold() {
    if (stream_ != nullptr) {
        const_cast<volatile int*>(words_)[0] = 1;
        cudaStreamSynchronize(stream_);
        cudaStreamDestroy(stream_);
    }
    if (words_ != nullptr) cudaFreeHost(words_);
}

bool SmHold::ends(cudaStream_t stream, std::chrono::milliseconds limit) {
    const auto start = std::chrono::steady_clock::now();
    while (true) {
        const cudaError_t state = cudaStreamQuery(stream);
        if (state != cudaErrorNotReady) {
            check(state, "query");
            return true;
        }
        if (std::chrono::steady_clock::now() - start > limit) return false;
        std::this_thread::yield();
    }
}

} // namespace ninferno::test
