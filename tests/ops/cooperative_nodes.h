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

struct KernelNodes {
    std::vector<const void*> kernels; // in the order of their launches
    int cooperative = 0;
    std::string too_wide; // the first cooperative grid without a place for every CTA
};

// The kernel nodes of `graph`, whose cooperative grids have `sms` SMs to stand on.
inline KernelNodes kernel_nodes(cudaGraph_t graph, int sms) {
    std::size_t count = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &count));
    KernelNodes out;
    for (const cudaGraphNode_t node : nodes) {
        cudaGraphNodeType type{};
        CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel) { continue; }
        cudaKernelNodeParams kernel{};
        CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &kernel));
        const auto* const entry = reinterpret_cast<const void*>(kernel.func);
        out.kernels.push_back(entry);
        cudaLaunchAttributeValue value{};
        CUDA_CHECK(cudaGraphKernelNodeGetAttribute(node, cudaLaunchAttributeCooperative, &value));
        if (value.cooperative == 0) { continue; }
        ++out.cooperative;
        const dim3 grid = kernel.gridDim, block = kernel.blockDim;
        const auto ctas  = static_cast<int>(grid.x * grid.y * grid.z);
        const int places =
            sms * kernel_resident_ctas_per_sm(entry, static_cast<int>(block.x * block.y * block.z),
                                              kernel.sharedMemBytes);
        if (ctas > places && out.too_wide.empty()) {
            out.too_wide = std::to_string(ctas) + " CTAs for " + std::to_string(places) + " places";
        }
    }
    return out;
}

// Captures what `body` launches on its stream as a graph with a companion, one of 9/16 of the
// board's SMs, as the engine has them, and one that leaves two of them, and returns the failures.
// Every cooperative grid, one at least, has to stand at once beside it, and the graph has to hold
// the kernels that it holds without one: no call falls back to another form for want of places.
inline int check_cooperative_grids(const std::string& what,
                                   const std::function<void(const DeviceContext&)>& body) {
    const DeviceContext device(0);
    const int sms = device.multiprocessor_count();
    std::vector<const void*> alone;
    int failures = 0;
    for (const int blocks : {0, std::max(sms * 9 / 16, 1), sms - 2}) {
        WeightWalk walk(
            WeightWalkShape{.blocks = std::max(blocks, 1), .warps = 4, .ahead_bytes = 1});
        CUDA_CHECK(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal));
        if (blocks != 0) { walk.begin(device.stream); }
        body(device);
        const int held = WeightWalk::sms_held(device.stream);
        if (blocks != 0) { walk.close(); }
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(device.stream, &graph));
        const KernelNodes nodes = kernel_nodes(graph, sms - held);
        CUDA_CHECK(cudaGraphDestroy(graph));
        if (blocks == 0) { alone = nodes.kernels; }
        const bool same = nodes.kernels == alone;
        if (nodes.cooperative != 0 && nodes.too_wide.empty() && same) { continue; }
        ++failures;
        std::cout << "FAIL " << what << " beside a companion of " << blocks << " of " << sms
                  << " SMs: " << nodes.cooperative << " cooperative grids"
                  << (nodes.too_wide.empty() ? "" : ", one of " + nodes.too_wide)
                  << (same ? "" : ", other kernels than without one") << "\n";
    }
    return failures;
}

} // namespace ninferno::test
