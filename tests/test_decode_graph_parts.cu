// DecodeGraphDefinition::part (core/decode_graph.h): the device runs or skips the parts of a
// captured graph at each replay. A chain of steps, each but the first a part inside the one before,
// stops where a value on the device says so. Every step changes a buffer in a way that shows a step
// lost, doubled or out of order, and the work behind the chain must find all of it done.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/pdl.cuh"
#include "support/cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

constexpr int kSteps = 6, kKernels = 5, kValues = 1 << 16;
constexpr std::uint32_t kLast = 777;

__global__ void change(std::uint32_t* values, std::uint32_t add) {
    ninferno::pdl::trigger_dependents();
    ninferno::pdl::wait_for_dependencies();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kValues; i += gridDim.x * blockDim.x) {
        values[i] = values[i] * 3 + add;
    }
}

__global__ void decide(const int* steps, int done, cudaGraphConditionalHandle next) {
    ninferno::pdl::wait_for_dependencies();
    cudaGraphSetConditional(next, done < *steps ? 1 : 0);
}

void launch_change(cudaStream_t stream, std::uint32_t* values, std::uint32_t add) {
    CUDA_CHECK(
        ninferno::pdl::launch({dim3(32), dim3(256), 0, stream}, true, false, change, values, add));
}

// What `steps` steps and the work behind them leave of a 1.
std::uint32_t expected(int steps, std::uint32_t add) {
    std::uint32_t value = 1;
    for (int i = 0; i < steps * kKernels; ++i) { value = value * 3 + add + i; }
    return value * 3 + kLast;
}

// Two two-block kernels. A reduced replay omits the first and runs just
// the first block of the second. Different parameters in the other profile
// make stale arguments or a late restoration visible.
__global__ void add_blocks(std::uint32_t* value, unsigned int n) {
    atomicAdd(value, n + blockIdx.x);
}

int reduced_replay(ninferno::DeviceContext& device, std::uint32_t* value) {
    using Definition  = ninferno::DecodeGraphDefinition;
    const auto stream = device.stream;
    auto capture      = [&](Definition& d, unsigned int n) {
        d.capture(stream, [&] {
            add_blocks<<<2, 1, 0, stream>>>(value, 10);
            CUDA_CHECK(cudaGetLastError());
            auto first = Definition::last_kernel(stream);
            add_blocks<<<2, 1, 0, stream>>>(value, n);
            CUDA_CHECK(cudaGetLastError());
            Definition::mark_pair(stream, first, dim3(1), 1);
        });
    };
    Definition a, b;
    capture(a, 20);
    capture(b, 30);
    ninferno::DecodeGraphExecutable executable;
    executable.instantiate(a);
    int failures = 0;
    auto expect  = [&](bool compact, std::uint32_t want) {
        std::uint32_t got = 0;
        CUDA_CHECK(cudaMemsetAsync(value, 0, sizeof(got), stream));
        executable.launch(stream, compact);
        CUDA_CHECK(cudaMemcpyAsync(&got, value, sizeof(got), cudaMemcpyDeviceToHost, stream));
        device.synchronize();
        if (got != want) {
            ++failures;
            std::cerr << "replay gave " << got << " expected " << want << '\n';
        }
    };
    if (executable.pair_rows() != 1) ++failures;
    expect(true, 20);
    expect(true, 20);
    expect(false, 62);
    expect(true, 20);
    executable.update(b);
    if (executable.pair_rows() != 0) ++failures;
    expect(true, 82);
    executable.update(a);
    a.reset();
    expect(true, 20);
    expect(false, 62);
    return failures;
}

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
        ninferno::DeviceArena storage(kValues * sizeof(std::uint32_t) + 256);
        auto* values = static_cast<std::uint32_t*>(storage.alloc_bytes(kValues * 4).data);
        auto* steps  = static_cast<int*>(storage.alloc_bytes(sizeof(int)).data);
        int failures = reduced_replay(device, values);

        const auto define = [&](ninferno::DecodeGraphDefinition& definition, std::uint32_t add) {
            const std::function<void(int)> step = [&](int i) {
                for (int k = 0; k < kKernels; ++k) {
                    launch_change(device.stream, values, add + i * kKernels + k);
                }
                if (i + 1 == kSteps) { return; }
                ninferno::DecodeGraphDefinition::part(
                    device.stream,
                    [&](cudaGraphConditionalHandle next) {
                        CUDA_CHECK(ninferno::pdl::launch({dim3(1), dim3(1), 0, device.stream}, true,
                                                         false, decide, steps, i + 1, next));
                    },
                    [&] { step(i + 1); });
            };
            definition.capture(device.stream, [&] {
                step(0);
                launch_change(device.stream, values, kLast);
            });
        };
        const auto replay = [&](ninferno::DecodeGraphExecutable& graph, std::uint32_t add,
                                const char* what) {
            std::vector<std::uint32_t> host(kValues);
            for (int round = 0; round < 10; ++round) {
                for (int n = 1; n <= kSteps; ++n) {
                    std::fill(host.begin(), host.end(), 1U);
                    CUDA_CHECK(cudaMemcpyAsync(values, host.data(), kValues * 4,
                                               cudaMemcpyHostToDevice, device.stream));
                    CUDA_CHECK(cudaMemcpyAsync(steps, &n, sizeof(n), cudaMemcpyHostToDevice,
                                               device.stream));
                    graph.launch(device.stream);
                    CUDA_CHECK(cudaMemcpyAsync(host.data(), values, kValues * 4,
                                               cudaMemcpyDeviceToHost, device.stream));
                    device.synchronize();
                    const auto wrong =
                        std::count_if(host.begin(), host.end(), [&](std::uint32_t value) {
                            return value != expected(n, add);
                        });
                    if (wrong != 0) {
                        std::cerr << what << ", " << n << " steps: " << wrong << " values wrong\n";
                        ++failures;
                    }
                }
            }
        };

        ninferno::DecodeGraphDefinition first;
        define(first, 5);
        // The steps' kernels, a decision before each part, and the work behind the chain.
        if (first.kernel_nodes() != kSteps * kKernels + (kSteps - 1) + 1) {
            std::cerr << "kernel nodes: " << first.kernel_nodes() << '\n';
            ++failures;
        }
        const auto expect_unrun = [&](const ninferno::DecodeGraphExecutable& of, bool unrun,
                                      const char* when) {
            if (of.parts_unrun() != unrun) {
                std::cerr << "parts " << (unrun ? "taken as run " : "not taken as run ") << when
                          << '\n';
                ++failures;
            }
        };
        ninferno::DecodeGraphExecutable graph;
        graph.instantiate(first);
        expect_unrun(graph, true, "before the first launch");
        graph.upload(device.stream);
        expect_unrun(graph, true, "after an upload");
        replay(graph, 5, "first definition");
        expect_unrun(graph, false, "after a launch");

        ninferno::DecodeGraphDefinition second;
        define(second, 11);
        if (!graph.try_update(second)) {
            std::cerr << "a definition of the same parts was rejected\n";
            ++failures;
        }
        expect_unrun(graph, true, "after an update");
        first.reset();
        second.reset();
        replay(graph, 11, "updated in place");
        ninferno::DecodeGraphDefinition plain;
        plain.capture(device.stream, [&] { launch_change(device.stream, values, kLast); });
        ninferno::DecodeGraphExecutable whole;
        whole.instantiate(plain);
        expect_unrun(whole, false, "in a graph without any");

        // A part that throws leaves nothing captured, and the stream usable.
        ninferno::DecodeGraphDefinition thrown;
        bool threw = false;
        try {
            thrown.capture(device.stream, [&] {
                launch_change(device.stream, values, 1);
                ninferno::DecodeGraphDefinition::part(
                    device.stream,
                    [&](cudaGraphConditionalHandle next) {
                        CUDA_CHECK(ninferno::pdl::launch({dim3(1), dim3(1), 0, device.stream}, true,
                                                         false, decide, steps, 0, next));
                    },
                    [&] {
                        launch_change(device.stream, values, 2);
                        throw std::runtime_error("the part");
                    });
            });
        } catch (const std::runtime_error&) { threw = true; }
        if (!threw || thrown.ready()) {
            std::cerr << "a part that throws did not end its capture\n";
            ++failures;
        }
        replay(graph, 11, "after a part that threw");

        // Outside a capture the part just runs, and nobody asks the condition.
        bool asked = false, ran = false;
        ninferno::DecodeGraphDefinition::part(
            device.stream, [&](cudaGraphConditionalHandle) { asked = true; }, [&] { ran = true; });
        if (asked || !ran) {
            std::cerr << "a part outside a capture did not just run\n";
            ++failures;
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " decode graph parts\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "decode graph parts: " << error.what() << '\n';
        return 1;
    }
}
