#include "core/tune_timer.h"

#include "core/device.h"
#include "core/device_class.h"
#include "core/pdl.cuh"

#include <algorithm>
#include <cstdint>
#include <exception>

namespace ninferno {
namespace {

__global__ void read_flush_kernel(const uint4* p, std::size_t n, unsigned* never) {
    unsigned acc = 0;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const uint4 v = p[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    // The buffer is zeros: the store never happens, but the loads cannot be dropped.
    if (acc == 0x9e3779b9U && never != nullptr) { *never = acc; }
}

// One thread holding the stream for `ns` nanoseconds (the GPU's global timer), outside the timed
// window: the host enqueues a sample's calls meanwhile (TuneTimer::set_lead_us).
__global__ void lead_kernel(unsigned long long ns) {
    unsigned long long t0 = 0, t = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < ns);
}

// N times four independent multiply-adds, each with constants of its own: 64 bytes of code a step.
template <int Kernel, int N>
__device__ __forceinline__ void straight_code(float (&v)[4]) {
    if constexpr (N > 0) {
        constexpr float c = static_cast<float>(Kernel * 4096 + N) * 1e-7F;
        v[0]              = __fmaf_rn(v[0], 1.0F + c, v[1] * 0.0F + static_cast<float>(N));
        v[1]              = __fmaf_rn(v[1], 1.0F - c, v[2] * 0.0F + static_cast<float>(N + 1));
        v[2]              = __fmaf_rn(v[2], 1.0F + 2 * c, v[3] * 0.0F + static_cast<float>(N + 2));
        v[3]              = __fmaf_rn(v[3], 1.0F - 2 * c, v[0] * 0.0F + static_cast<float>(N + 3));
        straight_code<Kernel, N - 1>(v);
    }
}

// 33 KB of code, run once by one warp. It lets the next launch start under it and waits for the one
// before, as the engine's norms do (core/pdl.cuh).
template <int Kernel>
__global__ void foreign_code_kernel(float seed, float* never) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    float v[4] = {seed, seed + 1, seed + 2, seed + 3};
    straight_code<4 * Kernel, 64>(v);
    straight_code<4 * Kernel + 1, 64>(v);
    straight_code<4 * Kernel + 2, 64>(v);
    straight_code<4 * Kernel + 3, 64>(v);
    // Never true for the seed, which the compiler does not know.
    if (v[0] + v[1] + v[2] + v[3] == 12345.0F) *never = v[0];
}

} // namespace

void launch_foreign_code(cudaStream_t stream) {
    int device = 0, sms = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    const pdl::LaunchConfig one_warp_an_sm{dim3(sms), dim3(32), 0, stream};
    const auto launch = [&](void (*kernel)(float, float*)) {
        CUDA_CHECK(
            pdl::launch_dependent(one_warp_an_sm, kernel, 1.0F, static_cast<float*>(nullptr)));
    };
    launch(foreign_code_kernel<0>);
    launch(foreign_code_kernel<1>);
    launch(foreign_code_kernel<2>);
    launch(foreign_code_kernel<3>);
}

TuneTimer::TuneTimer(cudaStream_t stream, int warm, int reps)
    : stream_(stream), warm_(warm), reps_(reps), start_(static_cast<std::size_t>(warm + reps)),
      stop_(static_cast<std::size_t>(warm + reps)) {
    try {
        const std::size_t want = std::min<std::size_t>(2 * device_class().l2_bytes, 256u << 20);
        if (want > 0) {
            flush_ = DeviceBuffer(want);
            flush_.fill(0);
        }
    } catch (const std::exception&) {
        flush_ = DeviceBuffer();
        (void)cudaGetLastError();
    }
    for (std::size_t r = 0; r < start_.size(); ++r) {
        CUDA_CHECK(cudaEventCreate(&start_[r]));
        CUDA_CHECK(cudaEventCreate(&stop_[r]));
    }
}

TuneTimer::~TuneTimer() {
    for (std::size_t r = 0; r < start_.size(); ++r) {
        if (start_[r] != nullptr) { (void)cudaEventDestroy(start_[r]); }
        if (stop_[r] != nullptr) { (void)cudaEventDestroy(stop_[r]); }
    }
}

void TuneTimer::flush() {
    if (flush_.bytes == 0) { return; }
    int device = 0, sms = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    read_flush_kernel<<<sms * 4, 512, 0, stream_>>>(static_cast<const uint4*>(flush_.p),
                                                    flush_.bytes / 16, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

void TuneTimer::lead() {
    if (lead_us_ <= 0.0) { return; }
    lead_kernel<<<1, 1, 0, stream_>>>(static_cast<unsigned long long>(lead_us_ * 1000.0));
    CUDA_CHECK(cudaGetLastError());
}

void TuneTimer::record(cudaEvent_t event) { CUDA_CHECK(cudaEventRecord(event, stream_)); }

std::vector<double> TuneTimer::elapsed_us(std::size_t first, std::size_t count) {
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    std::vector<double> us(count);
    for (std::size_t i = 0; i < count; ++i) {
        float ms = 0.0F;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_[first + i], stop_[first + i]));
        us[i] = ms * 1000.0;
    }
    return us;
}

float TuneTimer::median() {
    auto us = elapsed_us(static_cast<std::size_t>(warm_), static_cast<std::size_t>(reps_));
    std::nth_element(us.begin(), us.begin() + reps_ / 2, us.end());
    return static_cast<float>(us[static_cast<std::size_t>(reps_ / 2)]);
}

} // namespace ninferno
