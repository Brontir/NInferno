#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

namespace ninferno::models::qwen3_5::detail {

// Device StateImages, and what their sliding rings hold of the pool of ring pages (0 where a family
// keeps none in pages). They are one value because they are given and taken as one, by
// StateImageStore: no count of the images goes without the pages, and no other count is kept.
struct DeviceImages {
    std::uint32_t count      = 0;
    std::uint32_t ring_pages = 0;

    [[nodiscard]] friend constexpr bool operator==(DeviceImages, DeviceImages) noexcept = default;

    // Whether so many are there.
    [[nodiscard]] constexpr bool within(DeviceImages limit) const noexcept {
        return count <= limit.count && ring_pages <= limit.ring_pages;
    }

    // `op` on the counts and on the pages.
    template <class Op>
    [[nodiscard]] static constexpr DeviceImages both(DeviceImages left, DeviceImages right,
                                                     const Op& op) {
        return {.count      = op(left.count, right.count),
                .ring_pages = op(left.ring_pages, right.ring_pages)};
    }
};

// Concrete allocator quantities remain inside the Program boundary. These values describe one
// complete physical state or transition; ResourceManager never observes or reconstructs them.
struct PhysicalDeviceResources {
    std::uint32_t active_lanes     = 0;
    DeviceImages images;
    std::uint32_t main_kv_pages    = 0;
    std::uint32_t backend_kv_pages = 0;

    [[nodiscard]] friend constexpr bool operator==(PhysicalDeviceResources,
                                                   PhysicalDeviceResources) noexcept = default;
};

struct PhysicalHostResources {
    std::uint32_t state_slots = 0;
    std::size_t kv_bytes      = 0;

    [[nodiscard]] friend constexpr bool operator==(PhysicalHostResources,
                                                   PhysicalHostResources) noexcept = default;
};

struct PhysicalResources {
    PhysicalDeviceResources device;
    PhysicalHostResources host;

    [[nodiscard]] friend constexpr bool operator==(const PhysicalResources&,
                                                   const PhysicalResources&) noexcept = default;
};

struct PhysicalDemand {
    // Capacity owned by the active request through completion. A read-only State/KV source whose
    // lifetime remains with another surviving owner is part of global physical occupancy, not
    // this entitlement; an exclusive optional checkpoint in the active lineage is counted once
    // through that checkpoint ownership instead of through the primary binding.
    PhysicalResources active_entitlement;
    PhysicalResources reservation_added;
    PhysicalResources reservation_credit;
    PhysicalResources physical_peak_additional;
    PhysicalResources final_removed;
    PhysicalResources final_added;

    [[nodiscard]] friend constexpr bool operator==(const PhysicalDemand&,
                                                   const PhysicalDemand&) noexcept = default;
};

struct PhysicalDelta {
    PhysicalResources removed;
    PhysicalResources added;

    [[nodiscard]] friend constexpr bool operator==(const PhysicalDelta&,
                                                   const PhysicalDelta&) noexcept = default;
};

// Exact result of evaluating one complete target against the joint State/KV reference graph.
// It is deliberately not a sum of owner-local deltas: aliases and last-reference releases are
// settled once by unique physical identity before this value is produced.
struct PressureTargetProjection {
    PhysicalDelta unique_object_delta;
    PhysicalDelta ownership_transfer_delta;
    PhysicalDelta active_entitlement_delta;
    PhysicalResources source_optional_resources_added;
    // What a consumed source lets go of as it starts and shares with nobody but the victims: free
    // only then, with the last of them.
    PhysicalResources source_release_added;
    std::optional<bool> source_state_fork_required;
    std::optional<bool> source_text_prefix_fork_required;
    std::optional<bool> source_backend_prefix_fork_required;

    [[nodiscard]] friend constexpr bool
    operator==(const PressureTargetProjection&, const PressureTargetProjection&) noexcept = default;
};

} // namespace ninferno::models::qwen3_5::detail
