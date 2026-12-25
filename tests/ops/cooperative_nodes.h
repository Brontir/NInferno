#pragma once

// What the cooperative launches of a decode graph take beside the graph's companion: read from the
// captured nodes, without a replay.

#include "core/device.h"
#include "core/device_class.h"
#include "core/weight_walk.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace ninferno::test {

// Captures what `body` launches on its stream as a graph with a companion of 9/16 of the board's
// SMs, as the engine has them, and returns the failures: every cooperative grid, of which there
// must be one at least, has to stand on the other SMs at once.
inline int check_cooperative_grids(const std::string& what,
                                   const std::function<void(const DeviceContext&)>& body) {
    const DeviceContext device(0);
    const int sms = device.multiprocessor_count(), held = std::max(sms * 9 / 16, 1);
    WeightWalk walk(WeightWalkShape{.blocks = held, .warps = 4, .ahead_bytes = 1});
    CUDA_CHECK(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal));
    walk.begin(device.stream);
    body(device);
    walk.close();
    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(device.stream, &graph));
    std::size_t count = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &count));
    int cooperative = 0, failures = 0;
    for (const cudaGraphNode_t node : nodes) {
        cudaGraphNodeType type{};
        CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel) { continue; }
        cudaLaunchAttributeValue value{};
        CUDA_CHECK(cudaGraphKernelNodeGetAttribute(node, cudaLaunchAttributeCooperative, &value));
        if (value.cooperative == 0) { continue; }
        ++cooperative;
        cudaKernelNodeParams kernel{};
        CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &kernel));
        const dim3 grid = kernel.gridDim, block = kernel.blockDim;
        const auto ctas  = static_cast<int>(grid.x * grid.y * grid.z);
        const int places = (sms - held) * kernel_resident_ctas_per_sm(
                                              reinterpret_cast<const void*>(kernel.func),
                                              static_cast<int>(block.x * block.y * block.z),
                                              kernel.sharedMemBytes);
        if (ctas > places) {
            ++failures;
            std::cout << "FAIL " << what << ": a cooperative grid of " << ctas << " CTAs, "
                      << places << " have a place beside a companion of " << held << " of " << sms
                      << " SMs\n";
        }
    }
    CUDA_CHECK(cudaGraphDestroy(graph));
    if (cooperative == 0) {
        ++failures;
        std::cout << "FAIL " << what << ": no cooperative launch\n";
    }
    return failures;
}

} // namespace ninferno::test
