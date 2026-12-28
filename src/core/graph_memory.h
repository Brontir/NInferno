#pragma once

// What the driver keeps of a Device's memory for one instantiated CUDA graph, by its nodes alone:
// neither the size of their parameters below 1 KiB, nor replays, nor updates in place change it.
// Measured in fresh processes on graphs of 1 to 1600 kernel nodes, 32 of a size (drivers 580.178
// and 615.71): the RTX 2080 Ti, 3090 and 4090 give the same figures to the byte, the RTX 5070 Ti
// and 5090 those of their own architecture.
//   Up to sm_89, a step of 2.06 MiB for every 294 nodes begun: 2.06 MiB at 257 nodes, 4.13 at 440,
//   6.19 at 720, 8.3 at 1100, 12.4 at 1600.
//   On sm_120, 2 KiB for every place of a table of a power of two places that holds the nodes, and
//   0.6 KiB a node: 0.69 MiB at 256 nodes, 1.31 at 512, 2.25 at 560, 2.56 at 1024, 4.56 at 1100.
//   An eighth is added here for parameters above 1 KiB, which take more.

#include <bit>
#include <cstdint>

namespace ninferno {

[[nodiscard]] constexpr std::uint64_t graph_device_bytes(std::uint64_t nodes,
                                                         int compute_capability) noexcept {
    if (nodes == 0) { return 0; }
    if (compute_capability >= 100) { return std::bit_ceil(nodes) * 2304U + nodes * 717U; }
    constexpr std::uint64_t kStepNodes = 294, kStepBytes = 2112U << 10;
    return (nodes + kStepNodes - 1U) / kStepNodes * kStepBytes;
}

} // namespace ninferno
