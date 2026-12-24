#include "core/kernel_recording.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninferno {
namespace {

std::mutex turns;
std::atomic<cudaStream_t> recorded{nullptr};
thread_local bool records = false; // this thread has the turn

// Ends the capture of `stream`; the graph is the caller's.
cudaError_t end_capture(cudaStream_t stream, cudaGraph_t& graph) noexcept {
    recorded.store(nullptr);
    records = false;
    return cudaStreamEndCapture(stream, &graph);
}

struct Graph {
    cudaGraph_t graph = nullptr;

    ~Graph() {
        if (graph != nullptr) { (void)cudaGraphDestroy(graph); }
    }
};

void add_kernel(cudaGraphNode_t node, RecordedKernels& found) {
    ++found.launches;
    cudaKernelNodeParams kernel{};
    CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &kernel));
    if (!found.functions.insert(kernel.func).second) { return; }
    cudaFuncAttributes attributes{};
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel.func));
    found.frame_bytes =
        std::max(found.frame_bytes, static_cast<std::size_t>(attributes.localSizeBytes));
}

void add_kernels(cudaGraph_t graph, RecordedKernels& found) {
    std::size_t count = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    if (count != 0) { CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &count)); }
    for (const cudaGraphNode_t node : nodes) {
        cudaGraphNodeType type{};
        CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        switch (type) {
        case cudaGraphNodeTypeKernel:
            add_kernel(node, found);
            break;
        case cudaGraphNodeTypeMemcpy:
        case cudaGraphNodeTypeMemset:
        case cudaGraphNodeTypeHost:
        case cudaGraphNodeTypeEmpty:
        case cudaGraphNodeTypeWaitEvent:
        case cudaGraphNodeTypeEventRecord:
            break; // no kernel of ours
        default:
            throw std::logic_error("a kernel recording met a graph node of type " +
                                   std::to_string(static_cast<int>(type)));
        }
    }
}

} // namespace

KernelRecording::KernelRecording(const DeviceContext& device) : stream_(device.stream) {
    if (stream_ == nullptr || records) {
        throw std::logic_error("a kernel recording needs a stream, and is a thread's only one");
    }
    turn_ = std::unique_lock(turns);
    // Relaxed: the arenas may take host and device memory meanwhile.
    CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
    records = true;
    recorded.store(stream_);
}

KernelRecording::~KernelRecording() {
    if (stream_ == nullptr) { return; }
    Graph dropped;
    (void)end_capture(stream_, dropped.graph);
    (void)cudaGetLastError();
}

void KernelRecording::finish(RecordedKernels& found) {
    Graph held;
    CUDA_CHECK(end_capture(std::exchange(stream_, nullptr), held.graph));
    turn_.unlock();
    add_kernels(held.graph, found);
}

bool KernelRecording::on(cudaStream_t stream) noexcept {
    return stream != nullptr && recorded.load(std::memory_order_relaxed) == stream;
}

} // namespace ninferno
