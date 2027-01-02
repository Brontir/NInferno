#include "core/decode_graph.h"
#include "core/cuda_error.h"

#include "core/device.h"
#include "core/nvtx.h"
#include "core/pdl.cuh"
#include "core/units.h"

#include <algorithm>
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

// The graph a capturing stream captures into, and the nodes its next launch will depend on.
struct CaptureEnd {
    cudaGraph_t graph = nullptr;
    std::vector<cudaGraphNode_t> last;
};

CaptureEnd capture_end(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaGraph_t graph              = nullptr;
    const cudaGraphNode_t* last    = nullptr;
    std::size_t count              = 0;
#if CUDART_VERSION >= 13000
    CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &last, nullptr, &count));
#else
    CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &last, &count));
#endif
    if (status != cudaStreamCaptureStatusActive) {
        throw std::logic_error("a decode graph's capture has failed");
    }
    return {graph, {last, last + count}};
}

void discard_capture(cudaStream_t stream) noexcept {
    cudaGraph_t discard = nullptr;
    log_cuda_error("cudaStreamEndCapture(discard)", cudaStreamEndCapture(stream, &discard));
    destroy_graph(discard);
}

} // namespace

// CUDA node edits name nodes in the graph used to instantiate the
// executable. Keep that graph alive independently of definition lifetime.
struct DecodeGraphDefinition::Pair {
    cudaGraph_t owner      = nullptr;
    cudaGraphNode_t first  = nullptr;
    cudaGraphNode_t second = nullptr;
    dim3 grid{};
    std::uint32_t rows = 0;

    ~Pair() { destroy_graph(owner); }
};

// The capture under way on this thread.
struct DecodeGraphDefinition::Capture {
    static thread_local Capture* now;

    DecodeGraphDefinition& into;
    const cudaStream_t stream;
    WeightWalk* const walk;
    bool open = false; // the stream captures
    std::shared_ptr<Pair> pair;
    cudaGraph_t recorded = nullptr;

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
        into.parts_.push_back({graph, {}, {}});
        if (pair && recorded == graph) {
            pair->owner             = graph;
            into.parts_.back().pair = std::move(pair);
        }
        pair.reset();
        recorded                    = nullptr;
        const std::uint32_t kernels = count_kernel_nodes(graph);
        into.kernel_nodes_ += kernels;
        if (walk != nullptr) { into.parts_.back().companion = {walk, walk->plan(kernels)}; }
    }
};

thread_local DecodeGraphDefinition::Capture* DecodeGraphDefinition::Capture::now = nullptr;

DecodeGraphDefinition::~DecodeGraphDefinition() { reset(); }

DecodeGraphDefinition::DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept
    : parts_(std::exchange(other.parts_, {})), trace_id_(std::exchange(other.trace_id_, 0)),
      kernel_nodes_(std::exchange(other.kernel_nodes_, 0)),
      conditional_(std::exchange(other.conditional_, false)) {}

DecodeGraphDefinition& DecodeGraphDefinition::operator=(DecodeGraphDefinition&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    parts_        = std::exchange(other.parts_, {});
    trace_id_     = std::exchange(other.trace_id_, 0);
    kernel_nodes_ = std::exchange(other.kernel_nodes_, 0);
    conditional_  = std::exchange(other.conditional_, false);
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

cudaGraphNode_t DecodeGraphDefinition::last_kernel(cudaStream_t stream) {
    const auto* capture = Capture::now;
    if (!capture || capture->stream != stream) return nullptr;
    const auto end = capture_end(stream);
    if (end.last.size() != 1) return nullptr;
    cudaGraphNodeType type{};
    CUDA_CHECK(cudaGraphNodeGetType(end.last[0], &type));
    return type == cudaGraphNodeTypeKernel ? end.last[0] : nullptr;
}

void DecodeGraphDefinition::mark_pair(cudaStream_t stream, cudaGraphNode_t first, dim3 grid,
                                      std::uint32_t rows) {
    if (!first) return;
    const auto second = last_kernel(stream);
    auto* capture     = Capture::now;
    if (!second || second == first || capture->pair) return;
    const auto end    = capture_end(stream);
    capture->recorded = end.graph;
    auto& pair        = capture->pair;
    pair              = std::make_shared<Pair>();
    pair->first       = first;
    pair->second      = second;
    pair->grid        = grid;
    pair->rows        = rows;
}

void DecodeGraphDefinition::urgent(cudaStream_t stream) {
    const Capture* const capture = Capture::now;
    if (capture == nullptr || capture->stream != stream) { return; }
    const std::vector<cudaGraphNode_t> last = capture_end(stream).last;
    if (last.size() != 1) { return; }
    cudaGraphNodeType type{};
    CUDA_CHECK(cudaGraphNodeGetType(last[0], &type));
    if (type != cudaGraphNodeTypeKernel) { return; }
    cudaLaunchAttributeValue value{};
    value.priority = pdl::urgent_priority();
    CUDA_CHECK(cudaGraphKernelNodeSetAttribute(last[0], cudaLaunchAttributePriority, &value));
}

void DecodeGraphDefinition::part(cudaStream_t stream,
                                 const std::function<void(cudaGraphConditionalHandle)>& condition,
                                 const std::function<void()>& body) {
    Capture* const capture = Capture::now;
    if (capture == nullptr || capture->stream != stream) {
        body();
        return;
    }
    if (capture->walk != nullptr) { capture->walk->close(); }
    cudaGraph_t const graph = capture_end(stream).graph;
    cudaGraphConditionalHandle handle{};
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&handle, graph, 0, cudaGraphCondAssignDefault));
    condition(handle);

    // A stream captures into one graph at a time: leave this one, capture the part into the graph
    // its node brings, and go on here behind the node.
    const std::vector<cudaGraphNode_t> before = capture_end(stream).last;
    cudaGraphNodeParams part{};
    part.type               = cudaGraphNodeTypeConditional;
    part.conditional.handle = handle;
    part.conditional.type   = cudaGraphCondTypeIf;
    part.conditional.size   = 1;
    cudaGraphNode_t node    = nullptr;
#if CUDART_VERSION >= 13000
    CUDA_CHECK(cudaGraphAddNode(&node, graph, before.data(), nullptr, before.size(), &part));
#else
    CUDA_CHECK(cudaGraphAddNode(&node, graph, before.data(), before.size(), &part));
#endif
    const cudaGraph_t part_graph = part.conditional.phGraph_out[0];

    // Whatever happens in the part, the stream captures into `graph` again afterwards: the
    // definition's own capture ends there.
    const auto resume = [&] {
        return cudaStreamBeginCaptureToGraph(stream, graph, &node, nullptr, 1,
                                             cudaStreamCaptureModeThreadLocal);
    };
    cudaGraph_t ended = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(stream, &ended));
    cudaError_t error = cudaStreamBeginCaptureToGraph(stream, part_graph, nullptr, nullptr, 0,
                                                      cudaStreamCaptureModeThreadLocal);
    if (error == cudaSuccess) {
        try {
            body();
        } catch (...) {
            log_cuda_error("cudaStreamEndCapture(part)", cudaStreamEndCapture(stream, &ended));
            log_cuda_error("cudaStreamBeginCaptureToGraph(resume)", resume());
            throw;
        }
        error = cudaStreamEndCapture(stream, &ended);
    }
    const cudaError_t resumed = resume();
    CUDA_CHECK(error);
    CUDA_CHECK(resumed);
    capture->into.kernel_nodes_ += count_kernel_nodes(part_graph);
    capture->into.conditional_ = true;
}

bool DecodeGraphDefinition::ready() const noexcept { return !parts_.empty(); }

void DecodeGraphDefinition::reset() noexcept {
    for (Part& part : parts_) {
        if (!part.pair) destroy_graph(part.graph);
    }
    parts_.clear();
    trace_id_     = 0;
    kernel_nodes_ = 0;
    conditional_  = false;
}

DecodeGraphExecutable::~DecodeGraphExecutable() { reset(); }

DecodeGraphExecutable::DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept
    : parts_(std::exchange(other.parts_, {})), trace_id_(std::exchange(other.trace_id_, 0)),
      kernel_nodes_(std::exchange(other.kernel_nodes_, 0)),
      uploaded_(std::exchange(other.uploaded_, false)),
      parts_unrun_(std::exchange(other.parts_unrun_, false)) {}

DecodeGraphExecutable& DecodeGraphExecutable::operator=(DecodeGraphExecutable&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    parts_        = std::exchange(other.parts_, {});
    trace_id_     = std::exchange(other.trace_id_, 0);
    kernel_nodes_ = std::exchange(other.kernel_nodes_, 0);
    uploaded_     = std::exchange(other.uploaded_, false);
    parts_unrun_  = std::exchange(other.parts_unrun_, false);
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
            parts_.push_back({exec, {}, part.pair});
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
        // The modified nodes must present their full original state before
        // CUDA sees a different profile, even if it rejects that update.
        parts_[i].select(false);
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
        parts_[i].original  = parts_[i].source && parts_[i].source == definition.parts_[i].pair;
    }
    trace_id_     = definition.trace_id_;
    kernel_nodes_ = definition.kernel_nodes_;
    parts_unrun_  = definition.conditional_;
}

void DecodeGraphExecutable::upload(cudaStream_t stream) {
    nvtx::ScopedRange upload_range(nvtx::Name::CudaGraphUpload, nvtx::Category::Graph);
    if (!ready()) { throw std::logic_error("cannot upload an empty CUDA Graph executable"); }
    for (const Part& part : parts_) { CUDA_CHECK(cudaGraphUpload(part.exec, stream)); }
    if (!std::exchange(uploaded_, true)) {
        g_graph_uploads_unlaunched.fetch_add(1, std::memory_order_relaxed);
    }
}

std::uint32_t DecodeGraphExecutable::pair_rows() const noexcept {
    std::uint32_t rows = 0;
    for (const Part& p : parts_)
        if (p.original) rows = std::max(rows, p.source->rows);
    return rows;
}

void DecodeGraphExecutable::Part::select(bool compact) {
    compact = compact && original;
    if (reduced == compact) return;
    // Leave the cached choice unknown if a CUDA call throws. A later
    // installation or retry must set both nodes again.
    reduced.reset();
    CUDA_CHECK(cudaGraphNodeSetEnabled(exec, source->first, !compact));
    cudaKernelNodeParams params{};
    CUDA_CHECK(cudaGraphKernelNodeGetParams(source->second, &params));
    if (compact) params.gridDim = source->grid;
    CUDA_CHECK(cudaGraphExecKernelNodeSetParams(exec, source->second, &params));
    reduced = compact;
}

void DecodeGraphExecutable::launch(cudaStream_t stream, bool reduce_pair) {
    // This range executes for every replay; ranges in the captured body execute only at capture.
    nvtx::ScopedRange launch_range(nvtx::Name::CudaGraphLaunch, nvtx::Category::Graph);
    if (!ready()) { throw std::logic_error("cannot launch an empty CUDA Graph executable"); }
    for (auto& part : parts_) {
        part.select(reduce_pair);
        const auto exec       = part.exec;
        const auto& companion = part.companion;
        if (companion.plan != nullptr) { companion.walk->launch(*companion.plan, stream); }
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        if (companion.plan != nullptr) { companion.walk->launched(*companion.plan, stream); }
    }
    parts_unrun_ = false;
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
    parts_unrun_  = false;
}

} // namespace ninferno
