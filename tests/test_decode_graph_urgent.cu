// DecodeGraphDefinition::urgent (core/decode_graph.h): a short kernel that becomes ready behind a
// long grid of another branch gets a place before the grid's pending CTAs have had theirs. The
// grid's CTAs count themselves and fill an SM each; the short kernel writes down the count.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "support/cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <iostream>

namespace {

constexpr int kRounds  = 32; // of the grid: CTAs an SM
constexpr int kReplays = 5;

__device__ unsigned long long now_ns() {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

__device__ void spin(unsigned long long ns) {
    const unsigned long long from = now_ns();
    while (now_ns() - from < ns) {}
}

__global__ void long_grid(int* placed) {
    if (threadIdx.x == 0) { atomicAdd(placed, 1); }
    spin(10'000);
}

__global__ void before() { spin(40'000); }

__global__ void short_kernel(const volatile int* placed, int* seen) { *seen = *placed; }

} // namespace

int main() {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(count_err) || (count_err == cudaSuccess && count == 0)) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (count_err != cudaSuccess) {
        std::cerr << "cudaGetDeviceCount failed: " << cudaGetErrorString(count_err) << '\n';
        return 1;
    }

    try {
        ninferno::DeviceContext device(0);
        ninferno::CudaStream side(device);
        ninferno::CudaCompletionEvent fork(device), join(device);
        ninferno::DeviceArena storage(512);
        auto* placed   = static_cast<int*>(storage.alloc_bytes(sizeof(int)).data);
        auto* seen     = static_cast<int*>(storage.alloc_bytes(sizeof(int)).data);
        const int ctas = kRounds * device.device_class().sms;

        // The most CTAs of the grid the short kernel found placed, over the replays.
        const auto found = [&](bool urgent) {
            ninferno::DecodeGraphDefinition definition;
            definition.capture(device.stream, [&] {
                CUDA_CHECK(cudaMemsetAsync(placed, 0, sizeof(int), device.stream));
                fork.record(device.stream);
                fork.wait(side.get());
                before<<<1, 1, 0, device.stream>>>();
                ninferno::DecodeGraphDefinition::urgent(device.stream);
                long_grid<<<ctas, 1024, 0, side.get()>>>(placed);
                join.record(side.get());
                short_kernel<<<1, 1, 0, device.stream>>>(placed, seen);
                if (urgent) { ninferno::DecodeGraphDefinition::urgent(device.stream); }
                join.wait(device.stream);
                CUDA_CHECK(cudaGetLastError());
            });
            ninferno::DecodeGraphExecutable executable;
            executable.instantiate(definition);
            int most = 0;
            for (int i = 0; i < kReplays; ++i) {
                executable.launch(device.stream);
                int value = 0;
                CUDA_CHECK(cudaMemcpyAsync(&value, seen, sizeof(int), cudaMemcpyDeviceToHost,
                                           device.stream));
                device.synchronize();
                most = std::max(most, value);
            }
            return most;
        };
        const int plain = found(false), urgent = found(true);
        std::cout << "placed of " << ctas << " CTAs before the short kernel: " << plain
                  << ", urgent " << urgent << '\n';
        if (urgent > ctas / 2) {
            std::cerr << "an urgent kernel waited for the grid beside it\n";
            return 1;
        }

        // Nothing to raise: outside a capture, and behind a node that is no kernel.
        ninferno::DecodeGraphDefinition::urgent(device.stream);
        ninferno::DecodeGraphDefinition definition;
        definition.capture(device.stream, [&] {
            CUDA_CHECK(cudaMemsetAsync(placed, 0, sizeof(int), device.stream));
            ninferno::DecodeGraphDefinition::urgent(device.stream);
        });
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "OK\n";
    return 0;
}
