// Standalone probe of how the split of an SM's memory between shared memory and the L1 bounds the
// CTAs the SM runs, and of which CTAs of a kernel launched under another begin at once.
//
// Build:
//   nvcc -O2 -std=c++17 -arch=native tools/sm_split_probe.cu -o build/sm_split_probe
//
// Three tables, the first two for CTAs of 256 threads:
//   1. The CTAs an SM runs at once, by the dynamic shared memory of a CTA and the split a kernel
//      asks for (cudaFuncAttributePreferredSharedMemoryCarveout, per cent shared; "drv" asks for
//      none).
//   2. A kernel with a CTA an SM, launched as a dependent of a kernel that has CTAs on some of
//      the SMs, both asking for 12 % shared: how many of its CTAs begin while the first kernel
//      runs, which block numbers they are, and when the others begin and the early ones go on
//      after cudaGridDependencySynchronize, in microseconds after the first kernel's first CTA
//      ends. The second table needs a device that launches a kernel under another (sm_90 and up).
//
//   3. What a load of a kernel costs by what ran on another stream as it started. The kernel's
//      CTAs have four warps and 2 KiB of shared memory each, 24 KiB an SM, and read one table of
//      40 KiB again and again, each load by the last one's value: the clocks of a load say whether
//      the L1 holds the table. Before it nothing, or a kernel of 2 or 96 KiB a CTA, over when it is
//      launched or still running on half of the SMs, at last one of 2 KiB that asks for all of the
//      split as shared, as the weight walk does (src/core/weight_walk.cu). With the driver's split
//      and with one asked for; and how many of its CTAs begin before the other kernel's first ends.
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
#if __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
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
#if __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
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

// Table 3, the kernel on the other stream: tells the host that it runs, and keeps its SMs.
__global__ void __launch_bounds__(kThreads)
    holds(int* started, unsigned long long* span, int spins, int bytes) {
    extern __shared__ unsigned char shared[];
    if (threadIdx.x == 0) atomicAdd(started, 1);
    __syncthreads();
    spin(shared, spins, bytes);
    __syncthreads();
    if (threadIdx.x == 0) atomicMin(span + 2, now());
}

// And the one whose loads are timed: `loads` steps through the table, after one round that brings
// it in. clocks[b]: CTA b's clocks a load, times 16; span[0]: the first start of a CTA, span[1]:
// the last end.
constexpr int kLines = 320; // of 128 bytes: 40 KiB

__global__ void __launch_bounds__(128)
    reads(const int* table, int loads, unsigned* clocks, unsigned long long* began,
          unsigned long long* span, int bytes) {
    extern __shared__ unsigned char shared[];
    if (threadIdx.x == 0) {
        began[blockIdx.x] = now();
        atomicMin(span, began[blockIdx.x]);
    }
    int at = 0;
    for (int i = 0; i < kLines; ++i) at = table[at];
    const unsigned first = clock();
    for (int i = 0; i < loads; ++i) at = table[at];
    const unsigned last         = clock();
    shared[threadIdx.x % bytes] = static_cast<unsigned char>(at);
    if (threadIdx.x == 0) {
        clocks[blockIdx.x] = (last - first) * 16U / loads + (at < 0 ? 1U : 0U);
        atomicMax(span + 1, now());
    }
}

void loads_beside(const cudaDeviceProp& board, int spins) {
    constexpr int kLoads = 4 * kLines, kSmall = 2048, kLarge = 98304, kWaves = 48, kRuns = 5;
    constexpr int kMissed = 120; // more than any load of the L1, less than one of the L2
    const int sms = board.multiProcessorCount, ctas = kWaves * sms;
    int *table, *started;
    unsigned* clocks;
    unsigned long long *began, *span;
    check(cudaMalloc(&table, kLines * 128), "allocate");
    check(cudaMallocHost(&started, sizeof(int)), "allocate");
    check(cudaMalloc(&clocks, ctas * sizeof(*clocks)), "allocate");
    check(cudaMalloc(&began, ctas * sizeof(*began)), "allocate");
    check(cudaMalloc(&span, 3 * sizeof(*span)), "allocate");
    // One cycle through all lines, 167 lines a step.
    std::vector<int> host(kLines * 32, 0);
    for (int i = 0; i < kLines; ++i) host[i * 32] = (i + 167) % kLines * 32;
    check(cudaMemcpy(table, host.data(), kLines * 128, cudaMemcpyHostToDevice), "write");
    cudaStream_t other, own;
    check(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking), "stream");
    check(cudaStreamCreateWithFlags(&own, cudaStreamNonBlocking), "stream");
    check(cudaFuncSetAttribute(holds, cudaFuncAttributeMaxDynamicSharedMemorySize, kLarge),
          "the most shared memory");
    std::printf("\nA kernel that reads 40 KiB again and again, %d CTAs of %d bytes, by what ran on "
                "another stream; median of %d\n",
                ctas, kSmall, kRuns);
    std::printf("%-60s clocks a load, median | CTAs past %d, %% | begun beside it, %% | the "
                "kernel, us\n",
                "split asked, the other kernel", kMissed);
    std::vector<unsigned> seen(ctas);
    std::vector<unsigned long long> starts(ctas);
    for (const int split : {static_cast<int>(cudaSharedmemCarveoutDefault), 25, 100}) {
        for (int way = 0; way < 6; ++way) {
            const int bytes    = way == 0 ? 0 : way == 2 || way == 4 ? kLarge : kSmall;
            const bool running = way > 2, all = way == 5;
            std::vector<double> middle, missed, beside, time;
            for (int run = 0; run <= kRuns; ++run) { // the first is not read
                const unsigned long long t[3] = {~0ULL, 0, ~0ULL};
                check(cudaMemcpy(span, t, sizeof(t), cudaMemcpyHostToDevice), "clear");
                check(cudaDeviceSynchronize(), "synchronize");
                check(cudaFuncSetAttribute(reads, cudaFuncAttributePreferredSharedMemoryCarveout,
                                           split),
                      "the split");
                check(cudaFuncSetAttribute(holds, cudaFuncAttributePreferredSharedMemoryCarveout,
                                           all ? 100 : cudaSharedmemCarveoutDefault),
                      "the split");
                *static_cast<volatile int*>(started) = 0;
                if (bytes > 0) {
                    const int held            = running ? sms / 2 : sms;
                    cudaLaunchConfig_t config = {};
                    config.gridDim            = dim3(held);
                    config.blockDim           = dim3(kThreads);
                    config.dynamicSmemBytes   = bytes;
                    config.stream             = other;
                    check(cudaLaunchKernelEx(&config, holds, started, span, spins, bytes),
                          "launch");
                    while (*static_cast<volatile int*>(started) < held) {}
                    if (!running) check(cudaStreamSynchronize(other), "synchronize");
                }
                cudaLaunchConfig_t config = {};
                config.gridDim            = dim3(ctas);
                config.blockDim           = dim3(128);
                config.dynamicSmemBytes   = kSmall;
                config.stream             = own;
                check(cudaLaunchKernelEx(&config, reads, static_cast<const int*>(table), kLoads,
                                         clocks, began, span, kSmall),
                      "launch");
                check(cudaDeviceSynchronize(), "synchronize");
                unsigned long long s[3];
                check(
                    cudaMemcpy(starts.data(), began, ctas * sizeof(*began), cudaMemcpyDeviceToHost),
                    "read");
                check(cudaMemcpy(seen.data(), clocks, ctas * sizeof(unsigned),
                                 cudaMemcpyDeviceToHost),
                      "read");
                check(cudaMemcpy(s, span, sizeof(s), cudaMemcpyDeviceToHost), "read");
                if (run == 0) continue;
                std::nth_element(seen.begin(), seen.begin() + ctas / 2, seen.end());
                middle.push_back(seen[ctas / 2] / 16.0);
                missed.push_back(100.0 / ctas *
                                 std::count_if(seen.begin(), seen.end(),
                                               [](unsigned c) { return c > 16U * kMissed; }));
                beside.push_back(100.0 / ctas *
                                 std::count_if(starts.begin(), starts.end(),
                                               [&](unsigned long long b) { return b < s[2]; }));
                time.push_back((s[1] - s[0]) / 1e3);
            }
            const auto median = [](std::vector<double> v) {
                std::sort(v.begin(), v.end());
                return v[v.size() / 2];
            };
            std::string name = split == cudaSharedmemCarveoutDefault
                                   ? "driver's, "
                                   : std::to_string(split) + " %, ";
            name += bytes == 0 ? "none"
                               : std::to_string(bytes / 1024) + " KiB a CTA, " +
                                     (all ? "all asked, " : "") +
                                     (running ? "running on half the SMs" : "over");
            std::printf("%-60s %21.1f | %16.1f | %18.1f | %8.1f\n", name.c_str(), median(middle),
                        median(missed), running ? median(beside) : 0.0, median(time));
        }
    }
    check(cudaFree(table), "free");
    check(cudaFreeHost(started), "free");
    check(cudaFree(clocks), "free");
    check(cudaFree(began), "free");
    check(cudaFree(span), "free");
    check(cudaStreamDestroy(other), "stream");
    check(cudaStreamDestroy(own), "stream");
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
    loads_beside(board, spins);
    return 0;
}
