// core/kernel_recording.h: the kernels of a stretch of stream work are found with the largest frame
// and nothing of it runs; what cannot be recorded is an error, never a kernel passed by; after
// either the stream runs as before; two threads record in turn. GPU.
#include "core/cuda_error.h"
#include "core/device.h"
#include "core/kernel_recording.h"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

using namespace ninferno;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

template <class Call>
void expect_throws(Call&& call, const std::string& what) {
    try {
        call();
    } catch (const std::exception&) { return; }
    expect(false, what);
}

__global__ void store(int* out, int value) { *out = value; }

constexpr int kFrameWords = 512;

__global__ void store_through_frame(int* out, int value) {
    volatile int words[kFrameWords];
    for (int i = 0; i < kFrameWords; ++i) words[i] = value;
    *out = words[value & (kFrameWords - 1)];
}

struct Bench {
    DeviceContext device{0};
    int* word = nullptr;

    Bench() {
        CUDA_CHECK(cudaMalloc(&word, sizeof(int)));
        launch(7);
    }

    ~Bench() { (void)cudaFree(word); }

    void launch(int value) const { store<<<1, 1, 0, device.stream>>>(word, value); }

    int read() const {
        int value = 0;
        CUDA_CHECK(
            cudaMemcpyAsync(&value, word, sizeof(int), cudaMemcpyDeviceToHost, device.stream));
        device.synchronize();
        return value;
    }

    // Whatever a recording did, the stream runs again.
    void runs(int value, const std::string& after) const {
        launch(value);
        expect(read() == value, "the stream runs after " + after);
    }
};

void finds_what_does_not_run(const Bench& b) {
    bool called = false;
    RecordedKernels found;
    KernelRecording recording(b.device);
    expect(KernelRecording::on(b.device.stream) && !KernelRecording::on(b.device.transfer_stream),
           "the recording has the device's stream alone");
    expect_throws([&] { KernelRecording second(b.device); }, "one recording at a time on a thread");
    b.launch(1);
    b.launch(2);
    store_through_frame<<<1, 1, 0, b.device.stream>>>(b.word, 3);
    CUDA_CHECK(cudaMemsetAsync(b.word, 0, sizeof(int), b.device.stream));
    CUDA_CHECK(cudaLaunchHostFunc(
        b.device.stream, [](void* flag) { *static_cast<bool*>(flag) = true; }, &called));
    b.device.synchronize();
    recording.finish(found);
    expect(!KernelRecording::on(b.device.stream), "finish() gives the stream back");
    expect(found.launches == 3 && found.functions.size() == 2, "two kernels in three launches");
    expect(found.frame_bytes >= kFrameWords * sizeof(int),
           "the largest frame, " + std::to_string(found.frame_bytes) + " bytes");
    expect(b.read() == 7 && !called, "nothing of it ran");
    b.runs(4, "a recording");
}

void a_graph_is_an_error(const Bench& b) {
    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(b.device.stream, cudaStreamCaptureModeGlobal));
    store_through_frame<<<1, 1, 0, b.device.stream>>>(b.word, 5);
    CUDA_CHECK(cudaStreamEndCapture(b.device.stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    {
        KernelRecording recording(b.device);
        expect(cudaGraphLaunch(exec, b.device.stream) != cudaSuccess, "a graph's launch");
        (void)cudaGetLastError();
    }
    expect(b.read() == 4, "the graph did not run");
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
}

void a_wait_is_an_error(const Bench& b) {
    RecordedKernels found;
    KernelRecording recording(b.device);
    b.launch(6);
    (void)cudaStreamSynchronize(b.device.stream); // its own error, ignored
    expect_throws([&] { recording.finish(found); }, "finish() after a wait for the stream");
    (void)cudaGetLastError();
    b.runs(8, "a refused recording");
}

// Two Engines that start together: the second's recording begins when the first's has ended.
void another_thread_waits(const Bench& b) {
    std::atomic<bool> begun{false};
    RecordedKernels first, second;
    std::exception_ptr failed;
    KernelRecording recording(b.device);
    b.launch(11);
    std::thread other([&] {
        try {
            const Bench its;
            KernelRecording theirs(its.device);
            begun = true;
            its.launch(12);
            theirs.finish(second);
            expect(its.read() == 7, "nothing of the second recording ran");
        } catch (...) { failed = std::current_exception(); }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    expect(!begun, "a recording waits for another thread's");
    recording.finish(first);
    other.join();
    if (failed) { std::rethrow_exception(failed); }
    expect(first.launches == 1 && second.launches == 1, "each has its own kernels");
    expect(b.read() == 8, "nothing of the first recording ran");
}

void an_exception_drops_it(const Bench& b) {
    try {
        KernelRecording recording(b.device);
        b.launch(9);
        throw std::runtime_error("a step of the recorded work");
    } catch (const std::runtime_error&) {}
    expect(b.read() == 8, "a dropped recording runs nothing");
    b.runs(10, "a dropped recording");
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no CUDA device\n";
        return 77;
    }
    try {
        const Bench b;
        finds_what_does_not_run(b);
        a_graph_is_an_error(b);
        a_wait_is_an_error(b);
        another_thread_waits(b);
        an_exception_drops_it(b);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures ? "FAIL" : "OK") << " kernel recording\n";
    return failures ? 1 : 0;
}
