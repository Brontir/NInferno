#include "core/device_class.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ninferno {
namespace {

// Reads `n` 16-byte words of mapped pinned host memory the way the expert offload's staging copy
// does (ops/moe/moe_stage.cu: a grid of whole blocks streaming 16-byte loads).
__global__ void read_mapped_kernel(const int4* p, std::size_t n, int4* sink) {
    int4 acc{0, 0, 0, 0};
    for (std::size_t i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x; i < n;
         i += std::size_t{gridDim.x} * blockDim.x) {
        const int4 v = p[i];
        acc.x ^= v.x;
        acc.y ^= v.y;
        acc.z ^= v.z;
        acc.w ^= v.w;
    }
    if ((acc.x & acc.y & acc.z & acc.w) == 0x7f7f7f7f) { *sink = acc; }
}

} // namespace

double measure_host_read_bytes_per_s(int device) noexcept {
    constexpr std::size_t kBytes = std::size_t{128} << 20;
    int previous                 = 0;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    void* host          = nullptr;
    void* mapped        = nullptr;
    int4* sink          = nullptr;
    cudaEvent_t begin   = nullptr;
    cudaEvent_t end     = nullptr;
    cudaStream_t stream = nullptr;
    double best         = 0;
    int sms             = 0;
    if (cudaHostAlloc(&host, kBytes, cudaHostAllocMapped) == cudaSuccess &&
        cudaHostGetDevicePointer(&mapped, host, 0) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void**>(&sink), sizeof(int4)) == cudaSuccess &&
        cudaEventCreate(&begin) == cudaSuccess && cudaEventCreate(&end) == cudaSuccess &&
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess &&
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) == cudaSuccess) {
        std::fill_n(static_cast<unsigned char*>(host), kBytes, std::uint8_t{1});
        const auto* words = static_cast<const int4*>(mapped);
        const auto n      = kBytes / sizeof(int4);
        // One pass warms the mapping; the best of three timed passes is the rate.
        for (int pass = 0; pass < 4; ++pass) {
            (void)cudaEventRecord(begin, stream);
            read_mapped_kernel<<<4 * sms, 256, 0, stream>>>(words, n, sink);
            (void)cudaEventRecord(end, stream);
            float ms = 0;
            if (cudaEventSynchronize(end) != cudaSuccess ||
                cudaEventElapsedTime(&ms, begin, end) != cudaSuccess || ms <= 0) {
                best = 0;
                break;
            }
            if (pass > 0) { best = std::max(best, double(kBytes) / (double(ms) * 1e-3)); }
        }
    }
    if (stream != nullptr) { (void)cudaStreamDestroy(stream); }
    if (end != nullptr) { (void)cudaEventDestroy(end); }
    if (begin != nullptr) { (void)cudaEventDestroy(begin); }
    if (sink != nullptr) { (void)cudaFree(sink); }
    if (host != nullptr) { (void)cudaFreeHost(host); }
    (void)cudaGetLastError();
    (void)cudaSetDevice(previous);
    // To 0.5 GB/s: a decision priced from it moves only when the machine does.
    return std::floor(best / 0.5e9) * 0.5e9;
}

} // namespace ninferno
