#pragma once

// What a stretch of stream work would launch, found without running it. The stream captures the
// work as a graph, which is read and thrown away, never instantiated.

#include "core/device.h"

#include <cstddef>
#include <mutex>
#include <unordered_set>

namespace ninferno {

// The kernels some recordings found. The code of each is on the device (lazy module loading
// brings it with the kernel's first launch, or here with the question for its frame).
struct RecordedKernels {
    std::unordered_set<const void*> functions;
    std::size_t frame_bytes = 0; // the largest stack frame of a thread among them
    std::size_t launches    = 0;
};

// Records what is put on the device's stream from its construction to finish(). None of it runs,
// so what the device would write stays as it was, and DeviceContext::synchronize() returns at
// once. CUDA refuses what cannot be recorded, a graph's launch or another wait for this stream,
// and after a refused wait finish() throws even where the wait's own error was passed by. What
// goes to another stream runs as ever, unless it waits for this one: then it is recorded too. One
// recording at a time in a process: another thread's (a second Engine's start) waits for its turn.
class KernelRecording {
public:
    explicit KernelRecording(const DeviceContext& device);
    // Without finish() (an exception) the recording is dropped.
    ~KernelRecording();

    KernelRecording(const KernelRecording&)            = delete;
    KernelRecording& operator=(const KernelRecording&) = delete;

    void finish(RecordedKernels& found);

    // Whether a recording has the stream.
    [[nodiscard]] static bool on(cudaStream_t stream) noexcept;

private:
    cudaStream_t stream_;
    std::unique_lock<std::mutex> turn_;
};

} // namespace ninferno
