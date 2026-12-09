#include "runtime/engine/plan_prefill_routes.h"

#include "core/device_class.h"
#include "core/format_facts.h"
#include "ninferno/ops/linear.h"
#include "ops/generic/route_analyzer.h"
#include "ops/generic/route_query.h"
#include "runtime/engine/plan_dry_run.h"

#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <string_view>

namespace ninferno::runtime {
namespace {

namespace generic = ops::detail::generic;

// The kernel kind a generic route runs on (PlanPrefillKernel): by its family alone, as the
// choice's laws price a family's tiles (a schedule's tile is the family's to give).
PlanPrefillKernel kernel_of(generic::Family family) {
    switch (family) {
    case generic::Family::GgmlMmq:
        return PlanPrefillKernel::Mmq;
    case generic::Family::W4a8Mma:
        return PlanPrefillKernel::W4a8;
    case generic::Family::I8Mma:
    case generic::Family::Fp8BlockMma:
    case generic::Family::R8Mma:
    case generic::Family::GgmlVec:
    case generic::Family::W4a4Mma:
        return PlanPrefillKernel::OtherA8;
    case generic::Family::RegisterMma:
    case generic::Family::Scalar:
    case generic::Family::TiledMma:
    case generic::Family::StagedMma:
    case generic::Family::Nvfp4TiledMma:
        return PlanPrefillKernel::A16;
    }
    return PlanPrefillKernel::Unknown;
}

// The planned board's class, as the MoE route query builds it (plan_moe_routes.cpp class_of) and
// gpu_key_of (product/plan plan_speculation.cpp): the chip from the PCI id or the SM count, the
// board table's facts.
DeviceClass class_of(const PlanDeviceFacts& device) {
    DeviceClass d =
        synthetic_device_class(device.pci_device_id, device.compute_capability / 10,
                               device.compute_capability % 10, device.sms, 0, device.total_bytes);
    // A named variant's own board (#903 item 4: the TITAN V CEO Edition's clock, not the Quadro's).
    d.pci_subsystem_id     = device.pci_subsystem_id;
    d.pci_subsystem_unread = device.pci_subsystem_unread;
    d.facts                = machine_facts_of(d);
    return d;
}

} // namespace

void register_plan_prefill_route_query() {
    set_plan_prefill_route_query([](const PlanDeviceFacts& device, std::string_view format,
                                    double n, double k, bool gated, std::uint32_t tokens,
                                    ActivationMode activations) {
        const std::optional<QType> qtype = find_format(format);
        // The call's output rows: a gated pair's SwiGLU writes one of its two matrices' rows.
        const double rows = gated ? n / 2 : n;
        if (!qtype || device.compute_capability == 0 || tokens == 0 || rows < 1 || k < 1 ||
            rows != std::floor(rows) || k != std::floor(k) || rows > INT32_MAX || k > INT32_MAX) {
            return PlanPrefillKernel::Unknown;
        }
        const ops::LinearPolicy policy = activations == ActivationMode::Exact
                                             ? ops::LinearPolicy::A16Only
                                             : ops::LinearPolicy::AllowA8;
        try {
            // The kernel the call runs, not the one it asks (codex on #1276): the selector's route
            // as run_route resolves it for the engine's contiguous, aligned call with the workspace
            // it needs (the plan sizes it), so a layout demotion (an FP8 tile's rows off its
            // 128-row tiles) prices the A16 route the call takes.
            const std::optional<generic::ResolvedRoute> resolved = generic::resolved_route_query(
                class_of(device), *qtype, policy,
                gated ? generic::Epilogue::SwiGlu : generic::Epilogue::Store,
                static_cast<std::int32_t>(rows), static_cast<std::int32_t>(k),
                static_cast<std::int32_t>(tokens), std::numeric_limits<std::size_t>::max(), true);
            return resolved ? kernel_of(resolved->executed.family) : PlanPrefillKernel::Unknown;
        } catch (const std::exception&) {
            // A shape the described layout cannot hold, or a refusal of the selector's.
            return PlanPrefillKernel::Unknown;
        }
    });
}

void register_plan_linear_price_query() {
    set_plan_linear_price_query([](const PlanAnalyzerBoard& board, QType qtype, bool swiglu,
                                   std::int32_t n, std::int32_t k, std::int32_t tokens) {
        namespace ra = ops::route_analyzer;
        const auto card =
            ra::card_of(board.compute_capability, board.sms, board.clock_mhz, board.dram_gb_s);
        if (!card || n < 1 || k < 1 || tokens < 1) { return 0.0; }
        const auto ranked = ra::rank(
            *card, ra::Call{qtype, swiglu ? generic::Epilogue::SwiGlu : generic::Epilogue::Store, n,
                            k, tokens});
        return ranked.empty() ? 0.0 : ranked.front().ns;
    });
}

} // namespace ninferno::runtime
