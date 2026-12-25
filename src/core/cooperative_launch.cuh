#pragma once

// Grids whose CTAs wait for one another (cooperative_groups::this_grid().sync()): the board starts
// one once it has a place for every CTA. A decode graph's companion (core/weight_walk.h) keeps its
// SMs until the graph ends, so inside a graph such a grid may take the other SMs only: a wider one
// and the companion wait for each other until the companion gives up.
//
// Every cooperative launch goes through launch_cooperative, with a grid of at most cooperative_ctas
// (tools/audit/cooperative_launches.sh holds the sources to it).

#include "core/device.h" // CUDA_CHECK
#include "core/device_class.h"
#include "core/weight_walk.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninferno {

// The most CTAs of `kernel`, of `threads` threads and `dynamic_shared_bytes` each, that stand at
// once on the current device beside whatever a launch on `stream` finds there.
[[nodiscard]] inline int cooperative_ctas(const void* kernel, int threads,
                                          std::size_t dynamic_shared_bytes, cudaStream_t stream) {
    return kernel_resident_ctas_per_sm(kernel, threads, dynamic_shared_bytes) *
           (current_device_class().sms - WeightWalk::sms_held(stream));
}

template <class... Parameters, class... Arguments>
void launch_cooperative(void (*kernel)(Parameters...), dim3 grid, int threads,
                        std::size_t dynamic_shared_bytes, cudaStream_t stream,
                        Arguments&&... arguments) {
    const int most         = cooperative_ctas(reinterpret_cast<const void*>(kernel), threads,
                                              dynamic_shared_bytes, stream);
    const std::size_t ctas = std::size_t{grid.x} * grid.y * grid.z;
    if (most <= 0 || ctas > static_cast<std::size_t>(most)) {
        throw std::logic_error("a cooperative grid of " + std::to_string(ctas) + " CTAs where " +
                               std::to_string(most) + " have a place");
    }
    cudaLaunchAttribute cooperative{};
    cooperative.id              = cudaLaunchAttributeCooperative;
    cooperative.val.cooperative = 1;
    cudaLaunchConfig_t config{};
    config.gridDim          = grid;
    config.blockDim         = dim3(static_cast<unsigned>(threads));
    config.dynamicSmemBytes = dynamic_shared_bytes;
    config.stream           = stream;
    config.attrs            = &cooperative;
    config.numAttrs         = 1;
    CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, std::forward<Arguments>(arguments)...));
}

} // namespace ninferno
