#pragma once

#include "core/weight_walk.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninferno {

// cudaGraphInstantiate ran out of Device memory. A Program built at startup reports it as a
// capacity shortage (CapacityError), so a caller may plan again with less.
class GraphMemoryError final : public std::runtime_error {
public:
    explicit GraphMemoryError(const std::string& message) : std::runtime_error(message) {}
};

class DecodeGraphDefinition {
public:
    DecodeGraphDefinition() = default;
    ~DecodeGraphDefinition();

    DecodeGraphDefinition(const DecodeGraphDefinition&)            = delete;
    DecodeGraphDefinition& operator=(const DecodeGraphDefinition&) = delete;
    DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept;
    DecodeGraphDefinition& operator=(DecodeGraphDefinition&& other) noexcept;

    // With a `walk`, which must outlive the graph, each replay runs beside a companion that reads
    // the weights ahead of the captured dense calls (core/weight_walk.h).
    void capture(cudaStream_t stream, const std::function<void()>& body,
                 WeightWalk* walk = nullptr);
    // For a captured body, where all it has launched so far is joined on `stream` and nothing after
    // depends on more than its results: between a round's drafts and its verify. With a `walk` what
    // follows is a graph of its own, whose companion is its own matter. A drafter's 16-bit calls
    // each fill their SMs from 17 columns on and send a companion away for good: Muse Glimmer 1.5
    // with DFlash2's seven drafts, four sequences, RTX 4090, verified without one, 19.79 ms for
    // 19.10. Where they leave it a place it does not pay beside them: Qwen3.8-27B with seven
    // drafts on an RTX 5090, 12.26 ms a round with one trial for both, 12.19 with one for each.
    // Nothing outside a capture or without a `walk`.
    static void seam(cudaStream_t stream);
    // Two consecutive kernel submissions can have a host-known reduced
    // form. Record the first, then the second and its reduced grid. Only
    // a direct capture in the same graph part participates.
    [[nodiscard]] static cudaGraphNode_t last_kernel(cudaStream_t stream);
    static void mark_pair(cudaStream_t stream, cudaGraphNode_t first, dim3 grid,
                          std::uint32_t rows);

    // Within a body: gives the kernel launched last on `stream` the device's greatest priority, so
    // its CTAs go ahead of the pending ones of a grid that runs beside it. For a short kernel that
    // may become ready just after a long one of another branch: behind it, it waits until every CTA
    // of the long one has been placed. No branch waits for the other, as with an event. Nothing
    // outside a capture, or where the last launch was no kernel.
    static void urgent(cudaStream_t stream);
    // Within a body: captures work that each replay runs or skips, as the device decides there.
    // `condition` launches on `stream` the kernel that decides, whose cudaGraphSetConditional sets
    // the handle it is given; a replay starts with the handle at 0, which skips. `body` launches
    // the work itself, on the same stream, and may hold further parts. What is captured after the
    // call waits for all of the part, whether it ran or not. A companion ends before the first
    // part: it could not know which calls come. On a stream that is not being captured the part
    // just runs: `body` is called and nobody asks the condition.
    //
    // A part costs a replay about 5 us on an RTX 3060 and 9 us on an RTX 5090, its condition
    // kernel's launch among them, run or skipped. The first replay should run every part:
    // DecodeGraphExecutable::parts_unrun.
    static void part(cudaStream_t stream,
                     const std::function<void(cudaGraphConditionalHandle)>& condition,
                     const std::function<void()>& body);
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

    // The kernel nodes the captured graph holds (0 before a capture): the kernels a replay
    // launches, those of its parts (part()) in full, as if every replay ran them.
    [[nodiscard]] std::uint32_t kernel_nodes() const noexcept { return kernel_nodes_; }

    // The graphs it holds, launched one after another: one, and one more a seam.
    [[nodiscard]] std::size_t graphs() const noexcept { return parts_.size(); }

private:
    friend class DecodeGraphExecutable;

    // The companion of a graph: its plan and who launches it; none where no call is followed.
    struct Companion {
        WeightWalk* walk = nullptr;
        std::shared_ptr<const WeightWalk::Plan> plan;
    };

    struct Pair;
    struct Part {
        cudaGraph_t graph = nullptr;
        Companion companion;
        std::shared_ptr<Pair> pair; // if present, owns graph
    };

    struct Capture;

    std::vector<Part> parts_;
    std::uint64_t trace_id_     = 0;
    std::uint32_t kernel_nodes_ = 0;
    bool conditional_           = false; // holds a part()
};

class DecodeGraphExecutable {
public:
    DecodeGraphExecutable() = default;
    ~DecodeGraphExecutable();

    DecodeGraphExecutable(const DecodeGraphExecutable&)            = delete;
    DecodeGraphExecutable& operator=(const DecodeGraphExecutable&) = delete;
    DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept;
    DecodeGraphExecutable& operator=(DecodeGraphExecutable&& other) noexcept;

    void instantiate(const DecodeGraphDefinition& definition);
    // Installs a definition of the same topology; throws when CUDA rejects it.
    void update(const DecodeGraphDefinition& definition);
    // As update(), but false when CUDA rejects the definition (another topology). Either way no
    // CUDA error is left pending; after a rejection the installed parameters are unspecified, so
    // the caller installs a definition again before launching.
    [[nodiscard]] bool try_update(const DecodeGraphDefinition& definition);
    // Copies the installed definition to the device ahead of a launch. Launch this executable next:
    // from an upload with something to copy (the first, or one after an update to other launch
    // sizes) until this executable's next launch the driver runs every kernel of the process
    // slower, in graphs and outside them, and for good when the executable is destroyed first.
    // A small kernel in a graph then takes 0.87 us instead of 0.75 on an RTX 5090, 1.18 instead of
    // 1.06 on an RTX 4090, 0.99 instead of 0.89 on an RTX 4070 Ti, 1.43 instead of 1.16 on an RTX
    // 3090 and 1.29 instead of 1.00 on an RTX 3060 (driver 615.71), and no longer than before on an
    // RTX 2080 Ti and a Quadro GV100 (driver 580.178). graph_uploads_unlaunched() counts such
    // uploads.
    void upload(cudaStream_t stream);
    // When the caller proves that all these rows need only the second
    // stage, omit the first and let the second process just the live grid.
    [[nodiscard]] std::uint32_t pair_rows() const noexcept;
    void launch(cudaStream_t stream, bool reduce_pair = false);

    // Whether the installed definition has parts (DecodeGraphDefinition::part) and no launch yet:
    // its conditions should let the first one run them all. A launch that skips a part it has not
    // run since the instantiation or the last update leaves the driver in the slow state of an
    // upload (above): every kernel of the process takes 1.13 us instead of 0.86 on an RTX 3090
    // until that part runs once, and four requests of Qwen4 with an MTP chain lost 2 % for it on
    // an RTX 3090, a 4090 and a 5090.
    [[nodiscard]] bool parts_unrun() const noexcept { return parts_unrun_; }
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

private:
    struct Part {
        cudaGraphExec_t exec = nullptr;
        DecodeGraphDefinition::Companion companion; // the installed definition's
        std::shared_ptr<DecodeGraphDefinition::Pair> source;
        bool original               = false;
        std::optional<bool> reduced = false;
        void select(bool compact);
    };

    // Why CUDA rejects a definition for these graphs; nothing where it is installed.
    std::optional<std::string> updated(const DecodeGraphDefinition& definition);
    void install(const DecodeGraphDefinition& definition); // all but the graphs themselves

    std::vector<Part> parts_;
    std::uint64_t trace_id_     = 0;
    std::uint32_t kernel_nodes_ = 0;     // the installed definition's
    bool uploaded_              = false; // since the last launch
    bool parts_unrun_           = false;
};

// Only while a recorded graph body is being captured. Zero elsewhere, including
// untraced runs. Lab diagnostics can associate host records with actual replays.
[[nodiscard]] std::uint64_t recording_graph_id() noexcept;

// The kernel nodes every DecodeGraphExecutable::launch of this process has replayed so far (each
// launch adds its graph's kernel_nodes): a measurement's delta counts the kernels its decode
// launched through the graphs (spec-tune's graph_kernels).
[[nodiscard]] std::uint64_t graph_kernels_launched() noexcept;
// The DecodeGraphExecutable::launch calls of this process so far: over a measurement, the graph
// replays its kernels (graph_kernels_launched) came from.
[[nodiscard]] std::uint64_t graph_launches() noexcept;
// How many uploads of this process are still without a launch of their executable after them. One
// whose executable was destroyed first stays counted (DecodeGraphExecutable::upload). 0 once an
// Engine has started.
[[nodiscard]] std::uint64_t graph_uploads_unlaunched() noexcept;

} // namespace ninferno
