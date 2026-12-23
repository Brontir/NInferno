#pragma once

#include <cuda_runtime.h>

#include <chrono>

namespace ninferno::test {

// Kernels of another stream on the current device: they hold every SM but `free` (its whole shared
// memory, so no CTA with any runs beside) from the constructor's return to the destructor. What is
// launched meanwhile gets few places for its CTAs, one after another. Free no device memory and
// synchronize no device while this lives: both wait for every stream.
class SmHold {
public:
    explicit SmHold(int free);
    ~SmHold();
    SmHold(const SmHold&)            = delete;
    SmHold& operator=(const SmHold&) = delete;

    // Whether `stream` ends within `limit`.
    [[nodiscard]] static bool ends(cudaStream_t stream, std::chrono::milliseconds limit);

private:
    cudaStream_t stream_ = nullptr;
    int* words_          = nullptr; // pinned: [0] release, [1 + i] CTA i runs
};

} // namespace ninferno::test
