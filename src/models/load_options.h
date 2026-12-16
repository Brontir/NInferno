#pragma once

#include "ninferno/types.h"

#include <string_view>

namespace ninferno::models {

struct LoadOptions {
    EnginePurpose purpose          = EnginePurpose::Generation;
    bool vision                    = false;
    SpeculativeBackend speculative = SpeculativeBackend::None;
    ProposalHead proposal_head     = ProposalHead::Full;
    ActivationMode activations     = kDefaultActivationMode;
    float rope_yarn_factor         = 1.0F; // EngineOptions::rope_yarn_factor (Qwen 3.5)
    // EngineOptions::host_table: where Qwen4's engram table is bound (Device: Residency::Device;
    // Host and Auto: mapped pinned host memory; Disk: Residency::File, its rows read a call at a
    // time through a RAM row cache of host_table_cache_percent of them).
    HostTablePlacement host_table          = HostTablePlacement::Auto;
    std::uint32_t host_table_cache_percent = 3;
    // EngineOptions::expert_offload (not Off): the routed experts in mapped pinned host memory,
    // a Device cache of expert_cache_mib of them (ExpertOffload::Auto resolved by the plan
    // before the load), expert_cpu as EngineOptions::expert_cpu.
    bool experts_mapped            = false;
    std::uint32_t expert_cache_mib = 0;
    // Of the routed layers, the last this many (the MTP block's last) stay in the artifact's file
    // (artifact::Residency::Remote; the plan's DryRunPlan::expert_file_layers, #1574).
    std::uint32_t expert_file_layers = 0;
    bool expert_cpu                = false;

    bool operator==(const LoadOptions&) const = default;

    [[nodiscard]] bool mtp() const noexcept { return speculative == SpeculativeBackend::Mtp; }

    [[nodiscard]] bool dflash() const noexcept { return speculative == SpeculativeBackend::DFlash; }

    [[nodiscard]] bool dflash2() const noexcept {
        return speculative == SpeculativeBackend::DFlash2;
    }

    [[nodiscard]] bool masked_draft() const noexcept { return dflash() || dflash2(); }

    [[nodiscard]] bool proposal_enabled() const noexcept {
        return purpose == EnginePurpose::Generation && speculative != SpeculativeBackend::None &&
               proposal_head == ProposalHead::Optimized;
    }

    [[nodiscard]] std::string_view speculative_component() const noexcept {
        switch (speculative) {
        case SpeculativeBackend::None:
            return {};
        case SpeculativeBackend::Mtp:
            return "mtp";
        case SpeculativeBackend::DFlash:
            return "dflash";
        case SpeculativeBackend::DFlash2:
            return "dflash2";
        }
        return {};
    }
};

[[nodiscard]] constexpr bool is_masked_draft_backend(SpeculativeBackend backend) noexcept {
    return backend == SpeculativeBackend::DFlash || backend == SpeculativeBackend::DFlash2;
}

[[nodiscard]] inline LoadOptions load_options(const EngineOptions& options) noexcept {
    return {.purpose                  = options.purpose,
            .vision                   = options.enable_vision,
            .speculative              = options.speculative.backend,
            .proposal_head            = options.speculative.proposal_head,
            .activations              = options.activations,
            .rope_yarn_factor         = options.rope_yarn_factor,
            .host_table               = options.host_table,
            .host_table_cache_percent = options.host_table_cache_percent,
            .experts_mapped           = options.expert_offload != ExpertOffload::Off,
            .expert_cache_mib         = options.expert_cache_mib,
            .expert_file_layers       = options.expert_file_layers,
            .expert_cpu               = options.expert_cpu};
}

} // namespace ninferno::models
