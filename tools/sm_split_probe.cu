// Standalone probe of how the split of an SM's memory between shared memory and the L1 bounds the
// CTAs the SM runs, and of which CTAs of a kernel launched under another begin at once.
//
// Build:
//   nvcc -O2 -std=c++17 -arch=native tools/sm_split_probe.cu -o build/sm_split_probe
//
// Two tables, for CTAs of 256 threads:
//   1. The CTAs an SM runs at once, by the dynamic shared memory of a CTA and the split a kernel
//      asks for (cudaFuncAttributePreferredSharedMemoryCarveout, per cent shared; "drv" asks for
//      none).
//   2. A kernel with a CTA an SM, launched as a dependent of a kernel that has CTAs on some of
//      the SMs, both asking for 12 % shared: how many of its CTAs begin while the first kernel
//      runs, which block numbers they are, and when the others begin and the early ones go on
//      after cudaGridDependencySynchronize, in microseconds after the first kernel's first CTA
//      ends. The second table needs a device that launches a kernel under another (sm_90 and up).
//
// The wide tile's launch (src/ops/generic/generic_wide_shape.h, wide_begins_under and
// wide_early_ctas) rests on both.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

constexpr int kThreads = 256;

void check(cudaError_t error, const char* what) {
    if (error == cudaSuccess) return;
    std::printf("%s: %s\n", what, cudaGetErrorString(error));
    std::exit(1);
}

__device__ __forceinline__ unsigned long long now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Keeps its SM for `spins` writes of its shared memory.
__device__ __forceinline__ void spin(unsigned char* shared, int spins, int bytes) {
    unsigned x = threadIdx.x;
    for (int i = 0; i < spins; ++i) {
        x                        = x * 1664525U + 1013904223U;
        shared[(x >> 8) % bytes] = static_cast<unsigned char>(x);
    }
}

// Table 1: a CTA counts itself in, keeps the SM and counts itself out.
__global__ void __launch_bounds__(kThreads) counted(int* running, int* most, int spins, int bytes) {
    extern __shared__ unsigned char shared[];
    if (threadIdx.x == 0) atomicMax(most, atomicAdd(running, 1) + 1);
    __syncthreads();
    spin(shared, spins, bytes);
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(running, -1);
}

// Table 2, the kernel ahead. times[0]: the latest start of a CTA of it, times[1]: the earliest
// end.
__global__ void __launch_bounds__(kThreads) ahead(unsigned long long* times, int spins, int bytes) {
    extern __shared__ unsigned char shared[];
    cudaTriggerProgrammaticLaunchCompletion();
    if (threadIdx.x == 0) atomicMax(times, now());
    __syncthreads();
    spin(shared, spins, bytes);
    __syncthreads();
    if (threadIdx.x == 0) atomicMin(times + 1, now());
}

// And the one under it: when each CTA began, and when it went on behind the kernel ahead.
__global__ void __launch_bounds__(kThreads)
    under(unsigned long long* began, unsigned long long* went, int spins, int bytes) {
    extern __shared__ unsigned char shared[];
    if (threadIdx.x == 0) began[blockIdx.x] = now();
    cudaGridDependencySynchronize();
    if (threadIdx.x == 0) went[blockIdx.x] = now();
    spin(shared, spins, bytes);
}

template <class Kernel, class... Args>
void launch(bool dependent, int ctas, int shared, Kernel kernel, Args... args) {
    cudaLaunchConfig_t config = {};
    config.gridDim            = dim3(ctas);
    config.blockDim           = dim3(kThreads);
    config.dynamicSmemBytes   = shared;
    cudaLaunchAttribute attribute[1];
    attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs                                            = attribute;
    config.numAttrs                                         = dependent ? 1 : 0;
    check(cudaLaunchKernelEx(&config, kernel, args...), "launch");
}

void at_once(const cudaDeviceProp& board, int spins) {
    const int sms = board.multiProcessorCount;
    int *running, *most;
    check(cudaMalloc(&running, sizeof(int)), "allocate");
    check(cudaMalloc(&most, sizeof(int)), "allocate");
    const int sizes[]  = {2048, 5000, 9216, 15424, 24640, 32832, 42048, 49216, 58432, 61504, 98304};
    const int splits[] = {cudaSharedmemCarveoutDefault, 12, 20, 25, 33, 50, 100};
    std::printf("CTAs of %d threads an SM runs at once (%d by its threads)\n", kThreads,
                board.maxThreadsPerMultiProcessor / kThreads);
    std::printf("shared bytes a CTA \\ split asked, %% shared:   drv");
    for (const int split : splits) {
        if (split != cudaSharedmemCarveoutDefault) std::printf("%6d", split);
    }
    std::printf("\n");
    check(cudaFuncSetAttribute(counted, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304),
          "the most shared memory");
    for (const int bytes : sizes) {
        std::printf("%43d ", bytes);
        for (const int split : splits) {
            check(cudaFuncSetAttribute(counted, cudaFuncAttributePreferredSharedMemoryCarveout,
                                       split),
                  "the split");
            check(cudaMemset(running, 0, sizeof(int)), "clear");
            check(cudaMemset(most, 0, sizeof(int)), "clear");
            launch(false, 8 * sms, bytes, counted, running, most, spins, bytes);
            check(cudaDeviceSynchronize(), "synchronize");
            int seen = 0;
            check(cudaMemcpy(&seen, most, sizeof(int), cudaMemcpyDeviceToHost), "read");
            std::printf("%6.1f", static_cast<double>(seen) / sms);
        }
        std::printf("\n");
    }
    check(cudaFree(running), "free");
    check(cudaFree(most), "free");
}

void begins_under(const cudaDeviceProp& board, int spins) {
    constexpr int kSplit = 12, kTile = 9216, kLaunches = 3;
    const int sms = board.multiProcessorCount;
    unsigned long long *times, *began, *went;
    check(cudaMalloc(&times, 2 * sizeof(*times)), "allocate");
    check(cudaMalloc(&began, sms * sizeof(*began)), "allocate");
    check(cudaMalloc(&went, sms * sizeof(*went)), "allocate");
    std::vector<unsigned long long> host_began(sms), host_went(sms);
    check(cudaFuncSetAttribute(ahead, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304),
          "the most shared memory");
    check(cudaFuncSetAttribute(ahead, cudaFuncAttributePreferredSharedMemoryCarveout, kSplit),
          "the split");
    check(cudaFuncSetAttribute(under, cudaFuncAttributePreferredSharedMemoryCarveout, kSplit),
          "the split");
    std::printf("\nA kernel of %d CTAs of %d bytes under a kernel ahead, both at %d %% shared, "
                "%d launches\n",
                sms, kTile, kSplit, kLaunches);
    std::printf("ahead: bytes a CTA   CTAs   SMs free | began under it (blocks) | the others "
                "began, the early went on, us after its first end\n");
    const int counts[] = {sms / 4, sms * 5 / 8, sms * 9 / 10, sms - 6, sms};
    for (const int bytes : {15424, 61504}) {
        for (const int ctas : counts) {
            std::printf("%18d %6d %10d |", bytes, ctas, sms - ctas);
            // The first launch of a configuration sets the split and is not read.
            for (int at = 0; at <= kLaunches; ++at) {
                unsigned long long t[2] = {0, ~0ULL};
                check(cudaMemcpy(times, t, sizeof(t), cudaMemcpyHostToDevice), "clear");
                check(cudaMemset(began, 0, sms * sizeof(*began)), "clear");
                check(cudaMemset(went, 0, sms * sizeof(*went)), "clear");
                check(cudaDeviceSynchronize(), "synchronize");
                launch(false, ctas, bytes, ahead, times, spins, bytes);
                launch(true, sms, kTile, under, began, went, spins / 8, kTile);
                check(cudaDeviceSynchronize(), "synchronize");
                check(cudaMemcpy(host_began.data(), began, sms * sizeof(*began),
                                 cudaMemcpyDeviceToHost),
                      "read");
                check(
                    cudaMemcpy(host_went.data(), went, sms * sizeof(*went), cudaMemcpyDeviceToHost),
                    "read");
                check(cudaMemcpy(t, times, sizeof(t), cudaMemcpyDeviceToHost), "read");
                if (at == 0) continue;
                int early = 0, first = -1, last = -1;
                bool in_order        = true;
                long long late_began = 0, early_went = 0;
                for (int b = 0; b < sms; ++b) {
                    if (host_began[b] < t[1]) {
                        ++early;
                        if (first < 0) first = b;
                        in_order = in_order && (last < 0 || b == last + 1);
                        last     = b;
                        early_went =
                            std::max(early_went, static_cast<long long>(host_went[b] - t[1]));
                    } else {
                        late_began =
                            std::max(late_began, static_cast<long long>(host_began[b] - t[1]));
                    }
                }
                const std::string blocks = early == 0 ? std::string("none")
                                                      : std::to_string(first) + "-" +
                                                            std::to_string(last) +
                                                            (in_order ? "" : ", with gaps");
                std::printf(" %d (%s) %.1f %.1f |", early, blocks.c_str(), late_began / 1e3,
                            early_went / 1e3);
            }
            std::printf("\n");
        }
    }
    check(cudaFree(times), "free");
    check(cudaFree(began), "free");
    check(cudaFree(went), "free");
}

} // namespace

int main(int argc, char** argv) {
    const int spins = argc > 1 ? std::atoi(argv[1]) : 6000;
    cudaDeviceProp board;
    check(cudaGetDeviceProperties(&board, 0), "the device");
    std::printf("%s: %d SMs, %zu bytes of shared memory an SM, %zu a CTA at most\n", board.name,
                board.multiProcessorCount, board.sharedMemPerMultiprocessor,
                board.sharedMemPerBlockOptin);
    at_once(board, spins);
    if (board.major >= 9) begins_under(board, spins);
    return 0;
}
