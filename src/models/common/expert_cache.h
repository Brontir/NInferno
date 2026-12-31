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
// copies each missed expert over PCIe straight into the slot of the coldest expert it does not
// route and rewrites its table entries, so a miss crosses the bus once and no host decision sits
// between rounds (with a CLOCK's hand for the choice this fetch admission held 83 % of a call's
// experts where Strata's host rule held 75 %, +11..29 % tok/s on RTX 3060/3090/4090/5090; by heat
// 4 to 17 % fewer are missed, decision 344). Misses beyond the cache's slots (prefill) go to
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
// The words a staged call counts in (ops::MoeWeights::stage_stats): calls, distinct experts, read
// over PCIe, computed on the CPU, of decode calls and then of wider ones.
inline constexpr std::size_t kStageCounters = 8;

class ExpertCache {
public:
    // `layers`: the MoE layers whose banks are mapped host memory; each gets its tables, staging
    // and device cache attached. `bytes`: the VRAM the slots take (the same share of
    // every layer's experts, whole ones); where that is all of them, the banks themselves lie there
    // and no call is staged. `cpu`: the CPU computes a share of a staged call's misses
    // (EngineOptions:: expert_cpu; refused, with a line, for 3-bit-or-below IQ banks and builds
    // without CPU dots). Throws when a bank cannot relocate (ops::moe_expert_plane_bytes). The
    // scales of an NVFP4 bank whose experts share scale tiles are laid out anew in host memory,
    // each expert's in its own (ops::moe_own_scale_tiles).
    // `backing`: the artifact a layer's banks were bound from; a layer whose banks it left in the
    // file (artifact::Residency::Remote, #1574) has its misses read from there (ExpertFetch).
    // `relu2` / `relu2_clamp`: the experts' activation for the CPU pool (ops::host_moe::Layer);
    // the default is SwiGLU.
    // `keys_only`: the last ones, in whose blocks a prompt leaves keys and computes no experts
    // (Qwen's MTP block): no copies are started for them ahead.
    ExpertCache(std::vector<ops::MoeWeights*> layers, std::size_t keys_only, std::size_t bytes,
                bool cpu = false, const artifact::MaterializedArtifact* backing = nullptr,
                bool relu2 = false, float relu2_clamp = 0.0F);
    ~ExpertCache();
    // Counts the calls of a drafter's layer (an MTP block's) apart from the target's: its experts
    // may be larger and are routed to by drafts alone. Before any graph is captured.
    void count_drafter(ops::MoeWeights& layer);
    ExpertCache(const ExpertCache&)            = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    // Between two rounds on the stream the rounds run on: a round's graph waits for no prestaged
    // copies (ops::MoePrestage), so any that a prompt call left on their way land first. Every 64
    // rounds a snapshot of the staging counters (report(), describe()), logged every 1024. Never
    // waits for the device.
    void between_rounds(cudaStream_t stream);

    // Device memory of the cache for a prompt's calls (#2335): `bytes` of it, or an empty span
    // where the layers that can give theirs hold less. lend() before them and take_back() after
    // them, on their stream. Until then no call takes slots of a layer that has lent some, and no
    // recorded graph may run.
    [[nodiscard]] std::size_t lendable_bytes() const noexcept { return lendable_; }

    // The experts it has no slots for: what a prompt's call copies.
    [[nodiscard]] std::size_t missed_bytes() const noexcept;
    [[nodiscard]] DeviceSpan lend(std::size_t bytes, cudaStream_t stream);
    void take_back(cudaStream_t stream);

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
        // An expert's planes and their places in a slot, and the mapped banks' plane bases.
        ops::MoeExpertSlot slot;
        const std::uint8_t* bank[ops::kExpertPlanes] = {};
        // The planes of the whole bank: its experts' as a rule.
        std::array<std::size_t, ops::kExpertPlanes> whole{};
        std::uint8_t* slot_base                      = nullptr; // this layer's slots in the arena
        std::size_t table_at                         = 0;       // its first entry in the tables
        std::vector<int> slot_of;                               // expert -> slot or -1
        std::vector<int> expert_of;                             // slot -> expert or -1
        ops::MoeDeviceCache* device_cache = nullptr;            // of dev_caches_
        bool remote = false; // its banks in the file (bank[] all null)
        FetchLayer fetch;    // where they lie there
    };

    // f(layer, count) for each layer with slots in the lent range: its first `count`.
    template <class F>
    void lent_layers(const F& f) const;
    void write_entry(std::vector<const std::uint8_t*>& tables, int layer, int expert) const;
    void fill_slot(const Layer& l, int expert, int slot) const;
    [[nodiscard]] std::size_t planes_bytes() const noexcept;
    void own_scale_tiles();
    void place_banks(const artifact::MaterializedArtifact* backing);
    void place_divisors(const artifact::MaterializedArtifact* backing);

    std::vector<Layer> layers_;
    std::optional<PinnedHostBuffer> scale_tiles_; // own_scale_tiles
    std::size_t slot_count_ = 0, expert_count_ = 0, slot_bytes_ = 0;
    std::size_t lendable_ = 0; // of the arena's front: the layers before the first in the file
    std::size_t lent_     = 0; // of them, now
    DeviceBuffer arena_;
    DeviceBuffer divisors_; // the NVFP4 banks' divisors, which no slot carries
    DeviceBuffer tables_;   // per layer: kExpertPlanes * E pointers (plane-major)
    std::unique_ptr<ops::host_moe::Pool> pool_; // CPU experts (EngineOptions::expert_cpu)
    std::unique_ptr<ExpertFetch> fetch_;        // the file-resident layers' readers
    DeviceBuffer fetch_state_;
    DeviceBuffer zero_, state_;
    DeviceBuffer books_, heat_; // the layers' ops::MoeDeviceCache
    std::vector<ops::MoeDeviceCache> dev_caches_;
    DeviceBuffer stage_plan_;                  // ops::MoeWeights::stage_plan
    DeviceBuffer prefetch_plan_;               // ops::MoeWeights::prefetch_plan
    DeviceBuffer stats_;                       // ops::MoeWeights::stage_stats
    std::optional<PinnedHostBuffer> stats_memory_;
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
