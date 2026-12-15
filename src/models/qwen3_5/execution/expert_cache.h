#pragma once
// Expert offload, step 1a (the design follows Strata and Basalt; ОТЧЁТ_ninfer_Strata_Basalt_Ngram).
//
// The routed experts live in mapped pinned host memory (their banks bound with
// artifact::Residency::Mapped) and a VRAM cache holds a share of them. Per MoE layer the device
// tables (ops::MoeWeights::gate_up_experts / down_experts: each plane of each expert) point at an
// expert's cache slot when it is held and at its place in the mapped bank otherwise, where the
// expert kernels read it over PCIe. The tables are data, so a captured graph follows them.
//
// The cache follows the conversation by Strata's adaptive rule: the routing counters
// (ops::MoeWeights::expert_usage) are read every `every` rounds into decayed counts; in each layer
// the most-routed expert outside the cache (count >= min_count) takes the slot of the least-routed
// one in it when it leads by at least `min_gain`, and the `swaps` largest leads over all layers
// are made. A swap never makes a round wait: the leaving expert's entries point at the bank at
// once, the newcomer's copy runs on a side stream, and its entries point at the slot only once
// the copy has landed (a later round). Where an expert is read from changes no arithmetic: the
// output is the same bytes as with every expert in VRAM.
#include "core/device.h"
#include "ninferno/ops/moe.h"
#include "ops/host_moe/host_moe.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ninferno::models::qwen3_5::execution {

// Staging slots of the largest expert for a call's misses that no cache slot takes (prefill); the
// plan's dry run reserves the same (runtime/engine/plan_dry_run.cpp).
inline constexpr std::size_t kExpertStagingSlots = 256;
// CPU experts: the share of a call's misses copied over PCIe (of 256; 32/64/128 measured, 64 best
// on the RTX 3090 and 4070 stands) and the fewest misses a call hands the CPU at all.
inline constexpr int kExpertPcieShare256 = 64;
inline constexpr int kExpertCpuMinMisses = 4;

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
    // experts). `cpu`: the CPU computes a share of a staged call's misses (EngineOptions::
    // expert_cpu; refused, with a line, for 3-bit-or-below IQ banks and builds without CPU dots).
    // Throws when a bank cannot relocate (ops::moe_expert_plane_bytes).
    ExpertCache(std::vector<ops::MoeWeights*> layers, std::size_t bytes, ExpertCacheRule rule,
                bool cpu = false);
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
        ops::MoeWeights* weights = nullptr;
        int experts              = 0;
        // Six planes: gate/up's code, high and scale, then down's. One expert's bytes in each (0:
        // the bank lacks the plane), the mapped bank's plane bases, and each plane's offset in a
        // slot (256-byte aligned).
        std::size_t plane[6]        = {};
        const std::uint8_t* bank[6] = {};
        std::size_t at[6]           = {};
        std::size_t slot            = 0;       // one slot's bytes
        std::uint8_t* slot_base     = nullptr; // this layer's slots in the arena
        std::size_t table_at        = 0;       // its first entry in the tables
        std::vector<int> slot_of;              // expert -> slot or -1
        std::vector<int> expert_of; // slot -> expert or -1 (-1 also while its copy is in flight)
        std::vector<double> heat;   // decayed routing counts
    };

    struct Pending {
        int layer, expert, slot;
    };

    void write_entry(int layer, int expert);
    void fill_slot(const Layer& l, int expert, int slot, cudaStream_t stream);
    void publish_tables(cudaStream_t stream);
    void adapt(cudaStream_t stream);

    ExpertCacheRule rule_;
    std::vector<Layer> layers_;
    std::size_t slot_count_ = 0, expert_count_ = 0, slot_bytes_ = 0;
    DeviceBuffer arena_;
    DeviceBuffer tables_; // per layer: 3E gate/up then 3E down pointers (plane-major)
    DeviceBuffer usage_;  // per layer: E floats
    std::unique_ptr<ops::host_moe::Pool> pool_; // CPU experts (EngineOptions::expert_cpu)
    DeviceBuffer zero_, state_;
    int pcie_share256_  = 256;
    int cpu_min_misses_ = 4;
    bool device_mode_   = false; // the device-side CLOCK cache (any slot)
    DeviceBuffer clock_ints_, clock_bytes_;
    std::vector<ops::MoeDeviceCache> dev_caches_;
    DeviceBuffer stage_plan_;                  // ops::MoeWeights::stage_plan
    DeviceBuffer stats_;                       // ops::MoeWeights::stage_stats
    unsigned long long* stats_host_ = nullptr; // its pinned copy, sent with each snapshot
    DeviceBuffer staging_, call_tables_;       // the misses' staging (ops::MoeWeights::staging)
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
