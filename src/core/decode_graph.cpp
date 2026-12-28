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
#include <optional>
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

// LAB_SPLIT="FIRST,STEP": a four-byte memset after the FIRST-th kernel of a graph and after every
// STEP kernels from there, on an edge that is the only one out of its kernel and into the next.
void split_launch(cudaGraph_t graph) {
    static const std::pair<int, int> at = [] {
        int first = 0, step = 0;
        if (const char* v = std::getenv("LAB_SPLIT")) {
            (void)std::sscanf(v, "%d,%d", &first, &step);
        }
        return std::pair{first, step};
    }();
    if (at.first <= 0) { return; }
    static void* const word = [] {
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, 256));
        return p;
    }();
    std::size_t n = 1;
    cudaGraphNode_t node{};
    CUDA_CHECK(cudaGraphGetRootNodes(graph, nullptr, &n));
    if (n != 1) { return; }
    CUDA_CHECK(cudaGraphGetRootNodes(graph, &node, &n));
    int kernels = 0, next = at.first, put = 0;
    while (true) {
        cudaGraphNodeType type{};
        CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        kernels += type == cudaGraphNodeTypeKernel;
        std::size_t out = 0;
        CUDA_CHECK(cudaGraphNodeGetDependentNodes(node, nullptr, nullptr, &out));
        if (out == 0) { break; }
        std::vector<cudaGraphNode_t> to(out);
        std::vector<cudaGraphEdgeData> edge(out);
        CUDA_CHECK(cudaGraphNodeGetDependentNodes(node, to.data(), edge.data(), &out));
        std::size_t in = 0;
        CUDA_CHECK(cudaGraphNodeGetDependencies(to[0], nullptr, nullptr, &in));
        const bool plain = out == 1 && in == 1 && edge[0].from_port == 0 && edge[0].to_port == 0 &&
                           edge[0].type == 0;
        if (kernels >= next && plain) {
            cudaMemsetParams set{};
            set.dst         = word;
            set.elementSize = 4;
            set.width       = 1;
            set.height      = 1;
            cudaGraphNode_t mid{};
            CUDA_CHECK(cudaGraphRemoveDependencies(graph, &node, &to[0], &edge[0], 1));
            static const std::string kind =
                std::getenv("LAB_SPLIT_KIND") ? std::getenv("LAB_SPLIT_KIND") : "memset";
            if (kind == "empty") {
                CUDA_CHECK(cudaGraphAddEmptyNode(&mid, graph, &node, 1));
            } else if (kind == "event") {
                static cudaEvent_t const event = [] {
                    cudaEvent_t e{};
                    CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
                    return e;
                }();
                CUDA_CHECK(cudaGraphAddEventRecordNode(&mid, graph, &node, 1, event));
            } else {
                CUDA_CHECK(cudaGraphAddMemsetNode(&mid, graph, &node, 1, &set));
            }
            CUDA_CHECK(cudaGraphAddDependencies(graph, &mid, &to[0], nullptr, 1));
            ++put;
            if (at.second <= 0) { break; }
            next = kernels + at.second;
        }
        node = to[0];
    }
    static std::atomic<int> said{0};
    if (said.fetch_add(1) < 12) {
        std::fprintf(stderr, "LAB split: %d kernels on the path, %d splits\n", kernels, put);
    }
}

void discard_capture(cudaStream_t stream) noexcept {
    cudaGraph_t discard = nullptr;
    log_cuda_error("cudaStreamEndCapture(discard)", cudaStreamEndCapture(stream, &discard));
    destroy_graph(discard);
}

} // namespace

// The capture under way on this thread.
struct DecodeGraphDefinition::Capture {
    static thread_local Capture* now;

    DecodeGraphDefinition& into;
    const cudaStream_t stream;
    WeightWalk* const walk;
    bool open = false; // the stream captures

    Capture(DecodeGraphDefinition& definition, cudaStream_t on, WeightWalk* with)
        : into(definition), stream(on), walk(with) {
        now = this;
    }

    ~Capture() { // after a body that threw as well
        now = nullptr;
        if (open) { discard_capture(stream); }
        if (walk != nullptr) { walk->abandon(); }
    }

    Capture(const Capture&)            = delete;
    Capture& operator=(const Capture&) = delete;

    void begin() {
        if (walk != nullptr) { walk->begin(stream); }
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        open = true;
    }

    void end() {
        if (walk != nullptr) { walk->close(); }
        cudaGraph_t graph     = nullptr;
        open                  = false;
        const cudaError_t err = cudaStreamEndCapture(stream, &graph);
        if (err != cudaSuccess) {
            destroy_graph(graph);
            CUDA_CHECK(err);
        }
        split_launch(graph);
        into.parts_.push_back({graph, {}});
        const std::uint32_t kernels = count_kernel_nodes(graph);
        into.kernel_nodes_ += kernels;
        if (walk != nullptr) { into.parts_.back().companion = {walk, walk->plan(kernels)}; }
    }
};

thread_local DecodeGraphDefinition::Capture* DecodeGraphDefinition::Capture::now = nullptr;

DecodeGraphDefinition::~DecodeGraphDefinition() { reset(); }

DecodeGraphDefinition::DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept
    : parts_(std::exchange(other.parts_, {})), trace_id_(std::exchange(other.trace_id_, 0)),
      kernel_nodes_(std::exchange(other.kernel_nodes_, 0)) {}

DecodeGraphDefinition& DecodeGraphDefinition::operator=(DecodeGraphDefinition&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    parts_        = std::exchange(other.parts_, {});
    trace_id_     = std::exchange(other.trace_id_, 0);
    kernel_nodes_ = std::exchange(other.kernel_nodes_, 0);
    return *this;
}

void DecodeGraphDefinition::capture(cudaStream_t stream, const std::function<void()>& body,
                                    WeightWalk* walk) {
    nvtx::ScopedRange capture_range(nvtx::Name::CudaGraphCapture, nvtx::Category::Graph);
    reset();
    const auto id = next_trace_id();
    try {
        Capture capture(*this, stream, walk);
        capture.begin();
        const Recording scope(id);
        body();
        capture.end();
    } catch (...) {
        reset(); // of the graphs before the one that failed
        throw;
    }
    trace_id_ = id;
}

void DecodeGraphDefinition::seam(cudaStream_t stream) {
    Capture* const capture = Capture::now;
    if (capture == nullptr || capture->stream != stream || capture->walk == nullptr) { return; }
    capture->end();
    capture->begin();
}

bool DecodeGraphDefinition::ready() const noexcept { return !parts_.empty(); }

void DecodeGraphDefinition::reset() noexcept {
    for (Part& part : parts_) { destroy_graph(part.graph); }
    parts_.clear();
    trace_id_     = 0;
    kernel_nodes_ = 0;
}

DecodeGraphExecutable::~DecodeGraphExecutable() { reset(); }

DecodeGraphExecutable::DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept
    : parts_(std::exchange(other.parts_, {})), trace_id_(std::exchange(other.trace_id_, 0)),
      kernel_nodes_(std::exchange(other.kernel_nodes_, 0)),
      uploaded_(std::exchange(other.uploaded_, false)) {}

DecodeGraphExecutable& DecodeGraphExecutable::operator=(DecodeGraphExecutable&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    parts_        = std::exchange(other.parts_, {});
    trace_id_     = std::exchange(other.trace_id_, 0);
    kernel_nodes_ = std::exchange(other.kernel_nodes_, 0);
    uploaded_     = std::exchange(other.uploaded_, false);
    return *this;
}

void DecodeGraphExecutable::instantiate(const DecodeGraphDefinition& definition) {
    nvtx::ScopedRange instantiate_range(nvtx::Name::CudaGraphInstantiate, nvtx::Category::Graph);
    if (!definition.ready()) {
        throw std::logic_error("cannot instantiate an empty CUDA Graph definition");
    }
    reset();

    for (const DecodeGraphDefinition::Part& part : definition.parts_) {
        cudaGraphExec_t exec = nullptr;
        // The nodes' own priorities (an urgent launch's, pdl::launch), not the launch stream's.
        const cudaError_t err = cudaGraphInstantiateWithFlags(
            &exec, part.graph, cudaGraphInstantiateFlagUseNodePriority);
        if (err == cudaSuccess) {
            parts_.push_back({exec, {}});
            continue;
        }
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
            reset();
            throw GraphMemoryError(message);
        }
        reset(); // the parts before it
        throw std::runtime_error(message);
    }
    install(definition);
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

std::optional<std::string> DecodeGraphExecutable::updated(const DecodeGraphDefinition& definition) {
    nvtx::ScopedRange update_range(nvtx::Name::CudaGraphUpdate, nvtx::Category::Graph);
    if (!ready() || !definition.ready()) {
        throw std::logic_error("CUDA Graph update requires a definition and executable");
    }
    if (parts_.size() != definition.parts_.size()) {
        return std::to_string(definition.parts_.size()) + " graphs for " +
               std::to_string(parts_.size());
    }
    for (std::size_t i = 0; i < parts_.size(); ++i) {
        cudaGraphExecUpdateResultInfo result{};
        const cudaError_t err = exec_update(parts_[i].exec, definition.parts_[i].graph, result);
        if (rejected_update(err, result)) {
            return std::string(cudaGetErrorName(err)) + " (update result " +
                   std::to_string(static_cast<int>(result.result)) + ")";
        }
        if (err != cudaSuccess) { // the context's failure, not the definition's
            throw CudaError(err, "CUDA Graph executable update failed: " +
                                     std::string(cudaGetErrorName(err)));
        }
    }
    install(definition);
    return std::nullopt;
}

void DecodeGraphExecutable::update(const DecodeGraphDefinition& definition) {
    if (const auto refusal = updated(definition)) {
        throw std::runtime_error("CUDA Graph executable update failed: " + *refusal);
    }
}

bool DecodeGraphExecutable::try_update(const DecodeGraphDefinition& definition) {
    return !updated(definition);
}

void DecodeGraphExecutable::install(const DecodeGraphDefinition& definition) {
    for (std::size_t i = 0; i < parts_.size(); ++i) {
        parts_[i].companion = definition.parts_[i].companion;
    }
    trace_id_     = definition.trace_id_;
    kernel_nodes_ = definition.kernel_nodes_;
}

void DecodeGraphExecutable::upload(cudaStream_t stream) {
    nvtx::ScopedRange upload_range(nvtx::Name::CudaGraphUpload, nvtx::Category::Graph);
    if (!ready()) { throw std::logic_error("cannot upload an empty CUDA Graph executable"); }
    for (const Part& part : parts_) { CUDA_CHECK(cudaGraphUpload(part.exec, stream)); }
    if (!std::exchange(uploaded_, true)) {
        g_graph_uploads_unlaunched.fetch_add(1, std::memory_order_relaxed);
    }
}

void DecodeGraphExecutable::launch(cudaStream_t stream) {
    // This range executes for every replay; ranges in the captured body execute only at capture.
    nvtx::ScopedRange launch_range(nvtx::Name::CudaGraphLaunch, nvtx::Category::Graph);
    if (!ready()) { throw std::logic_error("cannot launch an empty CUDA Graph executable"); }
    for (const auto& [exec, companion] : parts_) {
        if (companion.plan != nullptr) { companion.walk->launch(*companion.plan, stream); }
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        if (companion.plan != nullptr) { companion.walk->launched(*companion.plan, stream); }
    }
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

bool DecodeGraphExecutable::ready() const noexcept { return !parts_.empty(); }

void DecodeGraphExecutable::reset() noexcept {
    for (Part& part : parts_) { destroy_graph_exec(part.exec); }
    parts_.clear();
    trace_id_     = 0;
    kernel_nodes_ = 0;
    uploaded_     = false; // an upload never launched stays counted
}

} // namespace ninferno
