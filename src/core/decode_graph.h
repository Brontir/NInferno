#pragma once

#include "core/weight_walk.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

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
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

    // The kernel nodes the captured graph holds (0 before a capture): the kernels a replay
    // launches, each paying the generation's launch time (spec/round_cost.h LaunchFacts).
    [[nodiscard]] std::uint32_t kernel_nodes() const noexcept { return kernel_nodes_; }

private:
    friend class DecodeGraphExecutable;

    // The companion of a graph: its plan and who launches it; none where no call is followed.
    struct Companion {
        WeightWalk* walk = nullptr;
        std::shared_ptr<const WeightWalk::Plan> plan;
    };

    cudaGraph_t graph_ = nullptr;
    Companion companion_;
    std::uint64_t trace_id_     = 0;
    std::uint32_t kernel_nodes_ = 0;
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
    void launch(cudaStream_t stream);
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

private:
    cudaGraphExec_t exec_ = nullptr;
    DecodeGraphDefinition::Companion companion_; // the installed definition's
    std::uint64_t trace_id_     = 0;
    std::uint32_t kernel_nodes_ = 0;     // the installed definition's
    bool uploaded_              = false; // since the last launch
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
