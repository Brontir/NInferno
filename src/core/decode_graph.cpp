#include "core/decode_graph.h"
#include "core/cuda_error.h"

#include "core/device.h"
#include "core/nvtx.h"
#include "core/units.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <utility>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninferno {
namespace {

void destroy_graph_exec(cudaGraphExec_t& exec) noexcept {
    if (exec != nullptr) {
        log_cuda_error("cudaGraphExecDestroy", cudaGraphExecDestroy(exec));
        exec = nullptr;
    }
}

void destroy_graph(cudaGraph_t& graph) noexcept {
    if (graph != nullptr) {
        log_cuda_error("cudaGraphDestroy", cudaGraphDestroy(graph));
        graph = nullptr;
    }
}

std::atomic<std::uint64_t> g_graph_kernels{0};
std::atomic<std::uint64_t> g_graph_launches{0};
std::atomic<std::uint64_t> g_graph_uploads_unlaunched{0};

// Optional, write-only lab telemetry. A definition, including each successful update,
// has a process-local number. Never use a graph address as a persistent identifier.
thread_local std::uint64_t capture_id = 0;

const char* trace_path() {
    static const char* path = std::getenv("NINFERNO_GRAPH_RECORD");
    return path;
}

std::uint64_t next_trace_id() {
    const char* path = trace_path();
    static std::atomic<std::uint64_t> next{1};
    return path && *path ? next.fetch_add(1, std::memory_order_relaxed) : 0;
}

struct Recording {
    std::uint64_t previous;

    explicit Recording(std::uint64_t id) : previous(std::exchange(capture_id, id)) {}

    ~Recording() { capture_id = previous; }
};

void record_replay(std::uint64_t id) {
    // The Linux lab reader uses the same monotonic clock. Launches are buffered, and a launch
    // hands the buffer to the OS once a quarter second has passed since the last hand-over, at
    // a cost of at most four writes a second. A process that dies while launching keeps all
    // but its last quarter second. Nothing writes between launches: the tail of a burst stays
    // buffered until the next launch or a clean stop, which flushes stdio (sys::leave).
    constexpr std::chrono::milliseconds kFlushEvery{250};
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    static std::mutex lock;
    const std::lock_guard guard(lock);
    static std::FILE* const out = std::fopen(trace_path(), "a");
    static auto flushed         = now;
    if (out == nullptr) { return; }
    std::fprintf(
        out, "%lld %llu\n",
        static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count()),
        static_cast<unsigned long long>(id));
    if (now - flushed >= kFlushEvery) {
        std::fflush(out);
        flushed = now;
    }
}

// The kernel nodes of a captured graph (0 when CUDA cannot list them).
std::uint32_t count_kernel_nodes(cudaGraph_t graph) noexcept {
    std::size_t n = 0;
    if (graph == nullptr) { return 0; }
    if (cudaGraphGetNodes(graph, nullptr, &n) != cudaSuccess) {
        (void)cudaGetLastError(); // its own failure only
        std::fprintf(stderr, "warning: a decode graph's nodes could not be listed (not counted)\n");
        return 0;
    }
    if (n == 0) { return 0; }
    std::vector<cudaGraphNode_t> nodes(n);
    if (cudaGraphGetNodes(graph, nodes.data(), &n) != cudaSuccess) {
        (void)cudaGetLastError();
        std::fprintf(stderr, "warning: a decode graph's nodes could not be listed (not counted)\n");
        return 0;
    }
    std::uint32_t kernels = 0;
    for (std::size_t i = 0; i < n; ++i) {
        cudaGraphNodeType type{};
        if (cudaGraphNodeGetType(nodes[i], &type) != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }
        if (type == cudaGraphNodeTypeKernel) { ++kernels; }
    }
    return kernels;
}

void discard_capture(cudaStream_t stream) noexcept {
    cudaGraph_t discard = nullptr;
    log_cuda_error("cudaStreamEndCapture(discard)", cudaStreamEndCapture(stream, &discard));
    destroy_graph(discard);
}

} // namespace

DecodeGraphDefinition::~DecodeGraphDefinition() { reset(); }

DecodeGraphDefinition::DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept
    : graph_(other.graph_), companion_(std::exchange(other.companion_, {})),
      trace_id_(std::exchange(other.trace_id_, 0)), kernel_nodes_(other.kernel_nodes_) {
    other.graph_        = nullptr;
    other.kernel_nodes_ = 0;
}

DecodeGraphDefinition& DecodeGraphDefinition::operator=(DecodeGraphDefinition&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    companion_    = std::exchange(other.companion_, {});
    trace_id_     = std::exchange(other.trace_id_, 0);
    graph_        = other.graph_;
    kernel_nodes_ = other.kernel_nodes_;

    other.graph_        = nullptr;
    other.kernel_nodes_ = 0;
    return *this;
}

void DecodeGraphDefinition::capture(cudaStream_t stream, const std::function<void()>& body,
                                    WeightWalk* walk) {
    nvtx::ScopedRange capture_range(nvtx::Name::CudaGraphCapture, nvtx::Category::Graph);
    reset();

    struct Following { // of the capture's calls, to its end on every path
        WeightWalk* walk;

        ~Following() {
            if (walk != nullptr) { walk->abandon(); }
        }
    } const following{walk};

    if (walk != nullptr) { walk->begin(stream); }
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));

    const auto id = next_trace_id();
    try {
        const Recording scope(id);
        body();
        if (walk != nullptr) { walk->close(); }
    } catch (...) {
        discard_capture(stream);
        throw;
    }

    cudaGraph_t graph = nullptr;

    cudaError_t err = cudaStreamEndCapture(stream, &graph);
    if (err != cudaSuccess) {
        destroy_graph(graph);
        CUDA_CHECK(err);
    }

    trace_id_     = id;
    graph_        = graph;
    kernel_nodes_ = count_kernel_nodes(graph_);
    if (walk != nullptr) { companion_ = {walk, walk->plan(kernel_nodes_)}; }
}

bool DecodeGraphDefinition::ready() const noexcept { return graph_ != nullptr; }

void DecodeGraphDefinition::reset() noexcept {
    destroy_graph(graph_);
    companion_    = {};
    trace_id_     = 0;
    kernel_nodes_ = 0;
}

DecodeGraphExecutable::~DecodeGraphExecutable() { reset(); }

DecodeGraphExecutable::DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept
    : exec_(other.exec_), companion_(std::exchange(other.companion_, {})),
      trace_id_(std::exchange(other.trace_id_, 0)), kernel_nodes_(other.kernel_nodes_),
      uploaded_(std::exchange(other.uploaded_, false)) {
    other.exec_         = nullptr;
    other.kernel_nodes_ = 0;
}

DecodeGraphExecutable& DecodeGraphExecutable::operator=(DecodeGraphExecutable&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    companion_          = std::exchange(other.companion_, {});
    trace_id_           = std::exchange(other.trace_id_, 0);
    exec_               = other.exec_;
    kernel_nodes_       = other.kernel_nodes_;
    uploaded_           = std::exchange(other.uploaded_, false);
    other.exec_         = nullptr;
    other.kernel_nodes_ = 0;
    return *this;
}

void DecodeGraphExecutable::instantiate(const DecodeGraphDefinition& definition) {
    nvtx::ScopedRange instantiate_range(nvtx::Name::CudaGraphInstantiate, nvtx::Category::Graph);
    if (!definition.ready()) {
        throw std::logic_error("cannot instantiate an empty CUDA Graph definition");
    }
    reset();

    cudaGraphExec_t exec = nullptr;
    // The nodes' own priorities (an urgent launch's, pdl::launch), not the launch stream's.
    const cudaError_t err = cudaGraphInstantiateWithFlags(&exec, definition.graph_,
                                                          cudaGraphInstantiateFlagUseNodePriority);
    if (err != cudaSuccess) {
        destroy_graph_exec(exec);
        // Instantiation failures are not sticky: clear the error so the context stays usable and
        // the caller can report or recover (a smaller context, chunk or draft depth).
        (void)cudaGetLastError();
        std::string message = std::string("CUDA Graph instantiation failed: ") +
                              cudaGetErrorName(err) + ": " + cudaGetErrorString(err);
        if (err == cudaErrorMemoryAllocation) {
            std::size_t free_bytes = 0, total_bytes = 0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
                char memory[96];
                std::snprintf(memory, sizeof(memory), " (%.0f MiB free of %.0f MiB)",
                              to_mib(free_bytes), to_mib(total_bytes));
                message += memory;
            }
            message += ". The session left too little device memory for its captured graphs: "
                       "use a smaller context or prefill chunk, or fewer draft tokens.";
            throw GraphMemoryError(message);
        }
        throw std::runtime_error(message);
    }
    exec_         = exec;
    companion_    = definition.companion_;
    trace_id_     = definition.trace_id_;
    kernel_nodes_ = definition.kernel_nodes_;
}

namespace {

// One cudaGraphExecUpdate. A rejected update is recorded as the thread's last CUDA error
// (cudaErrorGraphExecUpdateFailure) although the context stays usable: clear it here, or the next
// CUDA_CHECK(cudaGetLastError()) after any launch reports it as that launch's failure.
cudaError_t exec_update(cudaGraphExec_t exec, cudaGraph_t graph,
                        cudaGraphExecUpdateResultInfo& result) noexcept {
    const cudaError_t err = cudaGraphExecUpdate(exec, graph, &result);
    if (err == cudaErrorGraphExecUpdateFailure) { (void)cudaGetLastError(); }
    return err;
}

bool rejected_update(cudaError_t err, const cudaGraphExecUpdateResultInfo& result) noexcept {
    return err == cudaErrorGraphExecUpdateFailure ||
           (err == cudaSuccess && result.result != cudaGraphExecUpdateSuccess);
}

} // namespace

void DecodeGraphExecutable::update(const DecodeGraphDefinition& definition) {
    nvtx::ScopedRange update_range(nvtx::Name::CudaGraphUpdate, nvtx::Category::Graph);
    if (!ready() || !definition.ready()) {
        throw std::logic_error("CUDA Graph update requires a definition and executable");
    }

    cudaGraphExecUpdateResultInfo result{};
    const cudaError_t err = exec_update(exec_, definition.graph_, result);
    if (err != cudaSuccess && !rejected_update(err, result)) { // the context's failure
        throw CudaError(err, "CUDA Graph executable update failed: " +
                                 std::string(cudaGetErrorName(err)));
    }
    if (err != cudaSuccess || result.result != cudaGraphExecUpdateSuccess) {
        throw std::runtime_error(
            "CUDA Graph executable update failed: " + std::string(cudaGetErrorName(err)) +
            " (update result " + std::to_string(static_cast<int>(result.result)) + ")");
    }
    companion_    = definition.companion_;
    trace_id_     = definition.trace_id_;
    kernel_nodes_ = definition.kernel_nodes_;
}

bool DecodeGraphExecutable::try_update(const DecodeGraphDefinition& definition) {
    nvtx::ScopedRange update_range(nvtx::Name::CudaGraphUpdate, nvtx::Category::Graph);
    if (!ready() || !definition.ready()) {
        throw std::logic_error("CUDA Graph update requires a definition and executable");
    }

    cudaGraphExecUpdateResultInfo result{};
    const cudaError_t err = exec_update(exec_, definition.graph_, result);
    if (rejected_update(err, result)) { return false; }
    if (err != cudaSuccess) { // the context's failure, not the definition's
        throw CudaError(err, "CUDA Graph executable update failed: " +
                                 std::string(cudaGetErrorName(err)));
    }
    companion_    = definition.companion_;
    trace_id_     = definition.trace_id_;
    kernel_nodes_ = definition.kernel_nodes_;
    return true;
}

void DecodeGraphExecutable::upload(cudaStream_t stream) {
    nvtx::ScopedRange upload_range(nvtx::Name::CudaGraphUpload, nvtx::Category::Graph);
    if (!ready()) { throw std::logic_error("cannot upload an empty CUDA Graph executable"); }
    CUDA_CHECK(cudaGraphUpload(exec_, stream));
    if (!std::exchange(uploaded_, true)) {
        g_graph_uploads_unlaunched.fetch_add(1, std::memory_order_relaxed);
    }
}

void DecodeGraphExecutable::launch(cudaStream_t stream) {
    // This range executes for every replay; ranges in the captured body execute only at capture.
    nvtx::ScopedRange launch_range(nvtx::Name::CudaGraphLaunch, nvtx::Category::Graph);
    if (!ready()) { throw std::logic_error("cannot launch an empty CUDA Graph executable"); }
    if (companion_.plan != nullptr) { companion_.walk->launch(*companion_.plan, stream); }
    CUDA_CHECK(cudaGraphLaunch(exec_, stream));
    if (companion_.plan != nullptr) { companion_.walk->launched(*companion_.plan, stream); }
    if (std::exchange(uploaded_, false)) {
        g_graph_uploads_unlaunched.fetch_sub(1, std::memory_order_relaxed);
    }
    if (trace_id_ != 0) { record_replay(trace_id_); }
    g_graph_kernels.fetch_add(kernel_nodes_, std::memory_order_relaxed);
    g_graph_launches.fetch_add(1, std::memory_order_relaxed);
}

std::uint64_t recording_graph_id() noexcept { return capture_id; }

std::uint64_t graph_kernels_launched() noexcept {
    return g_graph_kernels.load(std::memory_order_relaxed);
}

std::uint64_t graph_launches() noexcept { return g_graph_launches.load(std::memory_order_relaxed); }

std::uint64_t graph_uploads_unlaunched() noexcept {
    return g_graph_uploads_unlaunched.load(std::memory_order_relaxed);
}

bool DecodeGraphExecutable::ready() const noexcept { return exec_ != nullptr; }

void DecodeGraphExecutable::reset() noexcept {
    destroy_graph_exec(exec_);
    companion_    = {};
    trace_id_     = 0;
    kernel_nodes_ = 0;
    uploaded_     = false; // an upload never launched stays counted
}

} // namespace ninferno
