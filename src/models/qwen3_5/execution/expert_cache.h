#pragma once
// Expert offload, step 1a (the design follows Strata and Basalt; ОТЧЁТ_ninfer_Strata_Basalt_Ngram).
//
// The routed experts live in mapped pinned host memory (their banks bound with
// artifact::Residency::Mapped) and a VRAM cache holds a share of them. Per MoE layer two device
// tables give every expert's gate/up and down base (ops::MoeWeights::gate_up_experts /
// down_experts): its cache slot when it is held, its place in the mapped bank otherwise, where the
// expert kernels read it over PCIe. The tables are data, so a captured graph follows them.
//
// The cache follows the conversation by Strata's adaptive rule: the routing counters
// (ops::MoeWeights::expert_usage) are read every `every` rounds into decayed counts; in each layer
// the most-routed expert outside the cache (count >= 2) takes the slot of the least-routed one in
// it when it leads by at least `min_gain`, and the `swaps` largest leads over all layers are made.
// A swap never makes a round wait: the leaving expert's entry points at the bank at once, the
// newcomer's copy runs on a side stream, and its entry points at the slot only once the copy has
// landed (a later round). Where an expert is read from changes no arithmetic: the output is the
// same bytes as with every expert in VRAM.
#include "core/device.h"
#include "ninferno/ops/moe.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ninferno::models::qwen3_5::execution {

struct ExpertCacheRule {
    int every       = 2;     // rounds between adaptations (Strata's mid-coverage curve)
    int swaps       = 192;   // at most this many swaps an adaptation
    float decay     = 0.92F; // the counts are multiplied by this at each adaptation
    float min_gain  = 1.5F;  // a newcomer leads the expert it replaces by at least this
    float min_count = 2.0F;  // ... and has at least this count
};

class ExpertCache {
public:
    // `layers`: the MoE layers whose banks are mapped host memory; each gets its tables and
    // counters attached. `bytes`: the VRAM the slots take (split evenly over the layers; whole
    // experts). Throws when a bank cannot relocate (ops::moe's single-plane rule).
    ExpertCache(std::vector<ops::MoeWeights*> layers, std::size_t bytes, ExpertCacheRule rule);
    ~ExpertCache();
    ExpertCache(const ExpertCache&)            = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    // Between two rounds on the stream the rounds run on: lands finished swaps and, every
    // rule.every rounds, chooses the next ones. Never waits for the device.
    void between_rounds(cudaStream_t stream);

    [[nodiscard]] std::size_t slots() const noexcept { return slot_count_; }

    [[nodiscard]] std::size_t experts() const noexcept { return expert_count_; }

    [[nodiscard]] std::size_t slot_bytes() const noexcept { return slot_bytes_; }

    // Assignments counted so far and the share of them whose expert was held (at count time).
    [[nodiscard]] double routed() const noexcept { return routed_; }

    [[nodiscard]] double held_share() const noexcept { return routed_ > 0 ? held_ / routed_ : 0.0; }

    [[nodiscard]] std::uint64_t swaps_made() const noexcept { return swaps_made_; }

    [[nodiscard]] std::string describe() const;

private:
    struct Layer {
        ops::MoeWeights* weights         = nullptr;
        int experts                      = 0;
        std::size_t gate_up              = 0;       // one expert's gate/up bytes
        std::size_t down                 = 0;       // its down bytes
        const std::uint8_t* bank_gate_up = nullptr; // mapped
        const std::uint8_t* bank_down    = nullptr;
        std::uint8_t* slot_base          = nullptr; // this layer's slots in the arena
        std::vector<int> slot_of;                   // expert -> slot or -1
        std::vector<int> expert_of; // slot -> expert or -1 (-1 also while its copy is in flight)
        std::vector<double> heat;   // decayed routing counts
    };

    struct Pending {
        int layer, expert, slot;
    };

    void write_entry(int layer, int expert);
    void publish_tables(cudaStream_t stream);
    void adapt(cudaStream_t stream);

    ExpertCacheRule rule_;
    std::vector<Layer> layers_;
    std::size_t slot_count_ = 0, expert_count_ = 0, slot_bytes_ = 0;
    DeviceBuffer arena_;
    DeviceBuffer tables_; // per layer: E gate/up then E down pointers
    DeviceBuffer usage_;  // per layer: E floats
    std::size_t table_entries_ = 0;
    // Two pinned mirrors of the tables, alternated: one may still be in a copy to the device.
    const std::uint8_t** mirror_[2] = {nullptr, nullptr};
    cudaEvent_t mirror_sent_[2]     = {nullptr, nullptr};
    int current_                    = 0;       // the mirror the next change goes to
    float* usage_snapshot_          = nullptr; // pinned
    cudaEvent_t snapshot_ready_     = nullptr;
    bool snapshot_pending_          = false;
    cudaStream_t copy_stream_       = nullptr;
    cudaEvent_t evictions_sent_     = nullptr;
    cudaEvent_t copies_landed_      = nullptr;
    std::vector<Pending> pending_;
    std::uint64_t round_ = 0, swaps_made_ = 0;
    double routed_ = 0.0, held_ = 0.0;
};

} // namespace ninferno::models::qwen3_5::execution
