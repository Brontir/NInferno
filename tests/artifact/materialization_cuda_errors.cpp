#include "artifact/binder.h"
#include "artifact/fixture.h"
#include "core/arena.h"
#include "core/host_pages.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <optional>
#include <thread>
#include <utility>

namespace {

enum class Failure { None, EventCreation, EventRecord, HostRegister, SlowUpload };

struct Trace {
    Failure failure                = Failure::None;
    bool injected                  = false;
    bool upload_pending            = false;
    bool released_during_upload    = false;
    std::size_t uploads            = 0;
    std::size_t host_pins          = 0; // by either of the two ways to one
    std::size_t host_releases      = 0;
    std::size_t device_allocations = 0;
    std::size_t device_releases    = 0;
};

Trace trace;
// The upload thread's calls under Failure::SlowUpload: begun and ended.
std::atomic<int> slow_begun{0}, slow_ended{0};

bool active() { return trace.failure != Failure::None; }

} // namespace

// Link-time wrappers affect only this test executable. The production path has no fault hooks.
extern "C" {
cudaError_t CUDARTAPI __real_cudaMalloc(void**, std::size_t);
cudaError_t CUDARTAPI __real_cudaMallocHost(void**, std::size_t);
cudaError_t CUDARTAPI __real_cudaHostRegister(void*, std::size_t, unsigned int);
cudaError_t CUDARTAPI __real_cudaFree(void*);
cudaError_t CUDARTAPI __real_cudaFreeHost(void*);
cudaError_t CUDARTAPI __real_cudaHostUnregister(void*);
cudaError_t CUDARTAPI __real_cudaEventCreateWithFlags(cudaEvent_t*, unsigned int);
cudaError_t CUDARTAPI __real_cudaEventRecord(cudaEvent_t, cudaStream_t);
cudaError_t CUDARTAPI __real_cudaMemcpyAsync(void*, const void*, std::size_t, cudaMemcpyKind,
                                             cudaStream_t);
cudaError_t CUDARTAPI __real_cudaStreamSynchronize(cudaStream_t);

cudaError_t CUDARTAPI __wrap_cudaMalloc(void** pointer, std::size_t bytes) {
    const auto status = __real_cudaMalloc(pointer, bytes);
    if (active() && status == cudaSuccess) { ++trace.device_allocations; }
    return status;
}

cudaError_t CUDARTAPI __wrap_cudaMallocHost(void** pointer, std::size_t bytes) {
    const auto status = __real_cudaMallocHost(pointer, bytes);
    if (active() && status == cudaSuccess) { ++trace.host_pins; }
    return status;
}

cudaError_t CUDARTAPI __wrap_cudaHostRegister(void* pointer, std::size_t bytes,
                                              unsigned int flags) {
    if (trace.failure == Failure::HostRegister) {
        trace.injected = true;
        return cudaErrorOperatingSystem;
    }
    const auto status = __real_cudaHostRegister(pointer, bytes, flags);
    if (active() && status == cudaSuccess) { ++trace.host_pins; }
    return status;
}

cudaError_t CUDARTAPI __wrap_cudaFree(void* pointer) {
    if (active()) { trace.released_during_upload |= trace.upload_pending; }
    const auto status = __real_cudaFree(pointer);
    if (active() && status == cudaSuccess) { ++trace.device_releases; }
    return status;
}

cudaError_t CUDARTAPI __wrap_cudaFreeHost(void* pointer) {
    if (active()) { trace.released_during_upload |= trace.upload_pending; }
    const auto status = __real_cudaFreeHost(pointer);
    if (active() && status == cudaSuccess) { ++trace.host_releases; }
    return status;
}

cudaError_t CUDARTAPI __wrap_cudaHostUnregister(void* pointer) {
    if (active()) { trace.released_during_upload |= trace.upload_pending; }
    const auto status = __real_cudaHostUnregister(pointer);
    if (active() && status == cudaSuccess) { ++trace.host_releases; }
    return status;
}

cudaError_t CUDARTAPI __wrap_cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) {
    if (trace.failure == Failure::EventCreation && !trace.injected) {
        trace.injected = true;
        *event         = nullptr;
        return cudaErrorMemoryAllocation;
    }
    return __real_cudaEventCreateWithFlags(event, flags);
}

cudaError_t CUDARTAPI __wrap_cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    if (trace.failure == Failure::EventRecord && !trace.injected) {
        trace.injected = true;
        return cudaErrorInvalidResourceHandle;
    }
    if (trace.failure == Failure::SlowUpload) {
        ++slow_begun;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const auto status = __real_cudaEventRecord(event, stream);
        ++slow_ended;
        return status;
    }
    return __real_cudaEventRecord(event, stream);
}

cudaError_t CUDARTAPI __wrap_cudaMemcpyAsync(void* destination, const void* source,
                                             std::size_t bytes, cudaMemcpyKind kind,
                                             cudaStream_t stream) {
    const auto status = __real_cudaMemcpyAsync(destination, source, bytes, kind, stream);
    if (active() && status == cudaSuccess) {
        trace.upload_pending = true;
        ++trace.uploads;
    }
    return status;
}

cudaError_t CUDARTAPI __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    const auto status = __real_cudaStreamSynchronize(stream);
    if (active() && status == cudaSuccess) { trace.upload_pending = false; }
    return status;
}
}

namespace ninferno::test {

void materialization_cuda_errors(DeviceContext& device) {
    using namespace artifact;
    using namespace artifact_fixture;
    Fixture fixture;
    fixture.write();
    for (const auto failure : {Failure::EventCreation, Failure::EventRecord}) {
        Reader reader(fixture.entry);
        Binder binder(reader);
        (void)binder.parameter("matrix", {2, 130});
        trace       = {.failure = failure};
        bool caught = false;
        try {
            (void)materialize(reader, std::move(binder).finish(), device);
        } catch (const ArtifactError&) { caught = true; }
        const auto result = std::exchange(trace, {});
        require(result.injected && caught, "CUDA loading error did not propagate as an exception");
        require(result.host_pins > 0 && result.device_allocations > 0 &&
                    result.host_pins == result.host_releases &&
                    result.device_allocations == result.device_releases,
                "failed loading leaked pinned or device allocations");
        require(!result.upload_pending && !result.released_during_upload,
                "failed loading released storage before completing submitted transfers");
        if (failure == Failure::EventRecord) {
            require(result.uploads > 0, "event failure did not exercise an in-flight upload");
        }
    }
    const Reader reader(fixture.entry);
    const auto start = [&](Upload upload) {
        Binder binder(reader);
        (void)binder.parameter("matrix", {2, 130});
        return materialize(reader, std::move(binder).finish(), device, nullptr, upload);
    };
    // An upload beside the caller that nobody waits for ends before its objects go, and before
    // others take their place.
    for (const bool replaced : {false, true}) {
        std::optional<MaterializedArtifact> other;
        if (replaced) { other.emplace(start(Upload::Done)); }
        slow_begun = slow_ended = 0;
        trace                   = {.failure = Failure::SlowUpload};
        {
            MaterializedArtifact begun = start(Upload::Beside);
            while (slow_begun == 0) { std::this_thread::yield(); }
            if (replaced) {
                begun = std::move(*other);
                require(slow_ended == slow_begun, "an upload went on after others took its place");
            }
        }
        const auto result = std::exchange(trace, {});
        require(slow_ended == slow_begun, "an upload outlived its objects");
        require(!result.upload_pending && !result.released_during_upload,
                "a dropped upload released storage before its submitted transfers completed");
    }
    // Where the driver pins no memory but its own, that serves.
    trace = {.failure = Failure::HostRegister};
    {
        constexpr std::size_t kBytes = std::size_t{3} << 20;
        const auto buffer            = PinnedHostBuffer::over(HostPages::make(kBytes), kBytes);
        std::memset(buffer.data(), 0x5a, buffer.size());
    }
    {
        const auto result = std::exchange(trace, {});
        require(result.host_pins == 1 && result.host_releases == 1,
                "a refused registration left no pinned memory, or some behind");
    }
    auto recovered = start(Upload::Done);
    std::array<std::byte, 528> received{};
    CUDA_CHECK(cudaMemcpy(received.data(), recovered.device_parent(reader.find("q5")).data,
                          received.size(), cudaMemcpyDeviceToHost));
    require(std::equal(received.begin(), received.end(), fixture.payload.begin() + 256),
            "successful loading after CUDA failure changed weight bytes");
}

} // namespace ninferno::test
