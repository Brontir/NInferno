#pragma once
// Expert offload (EngineOptions::expert_offload; the design follows Strata and Basalt).
//
// The routed experts live in mapped pinned host memory (their banks bound with
// artifact::Residency::Mapped) and a Device cache holds a share of them. Per MoE layer the device
// tables (ops::MoeWeights::gate_up_experts / down_experts: each plane of each expert) point at an
// expert's cache slot when it is held and at its place in the mapped bank otherwise. The tables
// are data, so a captured graph follows them.
//
// The cache lives on the device (ops::MoeDeviceCache): a staged call (ops/moe/moe_stage.cu)
// copies each missed expert over PCIe straight into the slot a CLOCK hand frees and rewrites its
// table entries, so a miss crosses the bus once and no host decision sits between rounds (CLOCK
// with this fetch admission held 83 % of a call's experts where Strata's host rule held 75 %,
// +11..29 % tok/s on RTX 3060/3090/4090/5090). Misses beyond the cache's slots (prefill) go to
// staging slots; with `cpu`, the CPU computes a share of them (ops/host_moe). Where an expert is
// read from changes no arithmetic: without the CPU the output is the same bytes as with every
// expert in Device memory.
#include "core/device.h"
#include "ninferno/types.h"
#include "ninferno/ops/moe.h"
#include "models/common/expert_fetch.h"
#include "ops/host_moe/host_moe.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ninferno::artifact {
class MaterializedArtifact;
}

namespace ninferno::models {

// Staging slots of the largest expert for a call's misses that no cache slot takes (prefill); the
// plan's dry run reserves the same (runtime/engine/plan_dry_run.cpp).
inline constexpr std::size_t kExpertStagingSlots = 256;
// CPU experts: the share of a call's misses copied over PCIe (of 256; 32/64/128 measured, 64 best
// on the RTX 3090 and 4070 stands) and the fewest misses a call hands the CPU at all.
inline constexpr int kExpertPcieShare256 = 64;
inline constexpr int kExpertCpuMinMisses = 4;

class ExpertCache {
public:
    // `layers`: the MoE layers whose banks are mapped host memory; each gets its tables, staging
    // and device cache attached. `bytes`: the VRAM the slots take (split evenly over the layers;
    // whole experts). `cpu`: the CPU computes a share of a staged call's misses (EngineOptions::
    // expert_cpu; refused, with a line, for 3-bit-or-below IQ banks and builds without CPU dots).
    // Throws when a bank cannot relocate (ops::moe_expert_plane_bytes).
    // `backing`: the artifact a layer's banks were bound from; a layer whose banks it left in the
    // file (artifact::Residency::Remote, #1574) has its misses read from there (ExpertFetch).
    ExpertCache(std::vector<ops::MoeWeights*> layers, std::size_t bytes, bool cpu = false,
                const artifact::MaterializedArtifact* backing = nullptr);
    ~ExpertCache();
    ExpertCache(const ExpertCache&)            = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    // Between two rounds on the stream the rounds run on: every 64 rounds a snapshot of the
    // staging counters (report(), describe()), logged every 1024. Never waits for the device.
    void between_rounds(cudaStream_t stream);

    [[nodiscard]] std::size_t slots() const noexcept { return slot_count_; }

    [[nodiscard]] std::size_t experts() const noexcept { return expert_count_; }

    [[nodiscard]] std::size_t slot_bytes() const noexcept { return slot_bytes_; }

    [[nodiscard]] std::string describe() const;

    // Its counters (RuntimeStats::expert_cache_*) as of the last snapshot.
    void report(RuntimeStats& out) const noexcept;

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
        std::vector<int> expert_of;            // slot -> expert or -1
        bool remote = false;                   // its banks in the file (bank[] all null)
        FetchLayer fetch;                      // where they lie there
    };

    void write_entry(std::vector<const std::uint8_t*>& tables, int layer, int expert) const;
    void fill_slot(const Layer& l, int expert, int slot) const;

    std::vector<Layer> layers_;
    std::size_t slot_count_ = 0, expert_count_ = 0, slot_bytes_ = 0;
    DeviceBuffer arena_;
    DeviceBuffer tables_; // per layer: 3E gate/up then 3E down pointers (plane-major)
    std::unique_ptr<ops::host_moe::Pool> pool_; // CPU experts (EngineOptions::expert_cpu)
    std::unique_ptr<ExpertFetch> fetch_;        // the file-resident layers' readers
    DeviceBuffer fetch_state_;
    DeviceBuffer zero_, state_;
    DeviceBuffer clock_ints_, clock_bytes_;
    std::vector<ops::MoeDeviceCache> dev_caches_;
    DeviceBuffer stage_plan_;                  // ops::MoeWeights::stage_plan
    DeviceBuffer stats_;                       // ops::MoeWeights::stage_stats
    DeviceBuffer histogram_;                   // lab: ops::MoeWeights::stage_histogram
    std::string histogram_path_;               // NINFERNO_LAB_EXPERT_HISTOGRAM
    DeviceBuffer trace_;                       // lab: ops::MoeWeights::stage_trace after its cursor
    std::string trace_path_;                   // NINFERNO_LAB_EXPERT_TRACE
    unsigned long long* stats_host_ = nullptr; // its pinned copy, sent with each snapshot
    DeviceBuffer staging_, call_tables_;       // the misses' staging (ops::MoeWeights::staging)
    // Prestaging (ops::MoePrestage, #1578): the slot map and plan, the copy stream and its events.
    DeviceBuffer prestage_maps_, prestage_plans_;
    cudaStream_t prestage_stream_   = nullptr;
    cudaEvent_t prestage_events_[2] = {};
    ops::MoePrestage prestage_{};
    std::size_t table_entries_ = 0;
    std::uint64_t round_       = 0;
};

} // namespace ninferno::models
