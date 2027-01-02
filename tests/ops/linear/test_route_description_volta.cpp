// A route's description on Volta (#653, describe_route): a TiledMma call of a CUTLASS-only format
// runs CUTLASS over the decoded copy only when the build has it, the band takes the call and its
// workspace holds a chunk; otherwise resolve_route demotes it to the A16 register MMA, never the
// scalar kernel while that can take the call (#1407), and the description says so (executed
// RegisterMma, Demotion::VoltaCopy, that route's workspace, tile and traffic). A MoE layer's
// shared expert under A16 has its copy reserved in moe_workspace_bytes as an A8 one's planes are
// (#1407: the Nemotron 3.5 MTP head's Q4_0 shared expert, A16, had none and ran scalar). Host only,
// on a substituted GV100 class (one board per process: the selector caches what it reads of the
// device).
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include "core/device_class.h"
#include "core/units.h"
#include "core/weight.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/route_query.h"
#include "ninferno/ops/moe.h"
#include "ninferno/ops/prefill_routes.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <iostream>
#include <optional>
#include <string>

namespace {

using namespace ninferno;
using namespace ninferno::test;
namespace generic = ninferno::ops::detail::generic;
using ops::LinearPolicy;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

// #1407 on the GV100: the Nemotron 3.5 MTP head's shared expert up projection (Q4_0, 3712 rows,
// K 2688, A16), a prefill call of 17 tokens, given the 1157376 bytes the MoE scratch had free for
// it, ran the scalar kernel (60 ms a call). Resolved, it runs the register MMA; and the MoE layer's
// workspace now holds the copy for the A16 shared expert, so in its own region the call runs
// CUTLASS (where the build has it).
void check_issue_1407(void* payload) {
    constexpr std::int32_t hidden = 2688, shared = 3712, experts = 4, inter = 512, tokens = 17;
    const auto up_host =
        quantized_weight::make_patterned_weight(QType::GGML_Q4_0, shared, hidden, 3U, {});
    const auto down_host =
        quantized_weight::make_patterned_weight(QType::GGML_Q4_0, hidden, shared, 5U, {});
    const Weight up   = up_host.device_weight(payload);
    const Weight down = down_host.device_weight(payload);
    const generic::Route tiled{generic::Family::TiledMma, 0};
    const generic::ResolvedRoute short_room =
        generic::resolve_route(tiled, up,
                               generic::CallLayout{.ldx            = hidden,
                                                   .tokens         = tokens,
                                                   .rows           = shared,
                                                   .epilogue       = generic::Epilogue::Store,
                                                   .workspace_free = std::size_t{1157376}});
    check(short_room.executed.family == generic::Family::RegisterMma &&
              generic::route_admits(short_room.executed, up, LinearPolicy::A16Only) &&
              short_room.reason == generic::Demotion::VoltaCopy,
          "#1407: the Q4_0 shared up without room for its copy runs the register MMA");

    // The MoE layer: the A16 shared expert's workspace (the copy) is reserved after the Op's
    // buffers, as for an A8 one: the bound exceeds the same layer's without a shared expert by at
    // least the copy (its activation buffers come on top).
    // The router in a format the patterned packer builds (it packs no BF16); the bound reads only
    // its shape.
    const auto router_host =
        quantized_weight::make_patterned_weight(QType::Q8_G32_FP16, experts, hidden, 7U, {});
    const auto gate_up_host =
        quantized_weight::make_patterned_weight(QType::GGML_Q4_0, experts * inter, hidden, 9U, {});
    const auto down_bank_host =
        quantized_weight::make_patterned_weight(QType::GGML_Q4_0, experts * hidden, inter, 11U, {});
    ops::MoeWeights layer;
    layer.router         = router_host.device_weight(payload);
    layer.gate_up        = gate_up_host.device_weight(payload);
    layer.down           = down_bank_host.device_weight(payload);
    layer.shared_gate_up = up;
    layer.shared_down    = down;
    layer.shared_policy  = LinearPolicy::A16Only;
    ops::MoeConfig config;
    config.top_k          = 2;
    config.activation     = ops::MoeActivation::Relu2;
    ops::MoeWeights plain = layer;
    plain.shared_gate_up  = Weight{};
    plain.shared_down     = Weight{};
    const ops::ScopedPrefillRoutes prefill(true);
    // From the widths of a prompt's call that the HMMA kernel leaves to the tiled route on.
    for (const std::int32_t t : {generic::kVoltaHmmaMaxTokens + 1, 512, 1024}) {
        const auto own = [&](const Weight& m) {
            return generic::workspace_capacity_bytes(
                {m.qtype, LinearPolicy::A16Only, m.n, m.k, generic::Epilogue::Store}, &m, t, t);
        };
        const std::size_t copy = std::max(own(up), own(down));
        const std::string at   = " at T = " + std::to_string(t);
        std::size_t with = 0, without = 0;
        try {
            with    = ops::moe_workspace_bytes(layer, config, t, t);
            without = ops::moe_workspace_bytes(plain, config, t, t);
        } catch (const std::exception& error) {
            check(false, "#1407: moe_workspace_bytes threw" + at + ": " + error.what());
            continue;
        }
        check(with >= without + copy, "#1407: the A16 shared expert's copy is reserved" + at);
        // In a build with the sm_70 CUTLASS kernel the copy is what the call needs, and in it the
        // shared up runs CUTLASS (no demotion).
        if (generic::volta_cutlass_compiled()) {
            check(copy > 0, "#1407: the copy is sized" + at);
            const generic::ResolvedRoute ran =
                generic::resolve_route(tiled, up,
                                       generic::CallLayout{.ldx      = hidden,
                                                           .tokens   = t,
                                                           .rows     = shared,
                                                           .epilogue = generic::Epilogue::Store,
                                                           .workspace_free = copy});
            check(ran.executed == tiled && ran.reason == generic::Demotion::None &&
                      generic::volta_cutlass_call_runs(generic::codec_of(up), shared, hidden, t,
                                                       false, copy),
                  "#1407: in its reserved region the shared up runs CUTLASS" + at);
        }
    }
}

} // namespace

int main() {
    if (ninferno::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    const ScopedDeviceClass scoped(
        synthetic_device_class(0x1DBA, 7, 0, 80, 6 * kMiB, std::size_t{32} * 1024 * kMiB));
    void* const payload      = reinterpret_cast<void*>(std::uintptr_t{1} << 32);
    constexpr std::int32_t n = 4096, k = 2048, tokens = 79;
    const generic::Route tiled{generic::Family::TiledMma, 0};
    int cutlass_only_formats = 0;
    for (const QType qtype :
         {QType::Q4_G64_FP16, QType::Q6_G64_FP16, QType::Q8_G32_FP16, QType::FP8_E4M3FN_ROW_BF16,
          QType::GGML_Q4_K, QType::GGML_Q5_K, QType::GGML_Q4_0, QType::GGML_Q6_K}) {
        const auto host = quantized_weight::make_patterned_weight(qtype, n, k, 7U, {});
        const Weight w  = host.device_weight(payload);
        if (!generic::supports(w)) continue;
        const std::string name = std::to_string(static_cast<int>(qtype));
        const bool only        = generic::volta_cutlass_only(generic::codec_of(w));
        // A build without the CUTLASS kernel (every tree but sm_70's) has no tiled route for a
        // CUTLASS-only format: the selection never asks a route that cannot take the call (#1407).
        if (only && !generic::volta_cutlass_compiled()) {
            ++cutlass_only_formats;
            check(!generic::route_admits(tiled, w, LinearPolicy::A16Only),
                  name + ": no CUTLASS kernel, no tiled route for a CUTLASS-only format");
            continue;
        }
        if (!generic::route_admits(tiled, w, LinearPolicy::A16Only)) continue;
        const auto ask         = [&](std::optional<std::size_t> free) {
            return generic::describe_route(device_class(), tiled, qtype, LinearPolicy::A16Only,
                                                   generic::Epilogue::Store, n, k, tokens, free);
        };
        // No workspace: the demotion is said for a CUTLASS-only format, and the tiled route stands
        // for one with a tile of its own.
        const auto none = ask(std::nullopt);
        check(none.has_value(), name + ": described without workspace");
        if (!none) continue;
        check(generic::volta_tiled_refused(generic::codec_of(w), n, k, tokens, false,
                                           std::nullopt) == only,
              name + ": the rule refuses a workspace-less call exactly for CUTLASS-only formats");
        if (only) {
            ++cutlass_only_formats;
            // The A16 register MMA, admitted for the weight: not the scalar kernel (#1407).
            const generic::Route ran = none->resolved.executed;
            check(none->resolved.asked == tiled && ran.family == generic::Family::RegisterMma &&
                      generic::route_admits(ran, w, LinearPolicy::A16Only) &&
                      none->resolved.reason == generic::Demotion::VoltaCopy,
                  name + ": no workspace runs the register MMA and says why");
            // The description carries the executed route's workspace, tile and traffic, not the
            // tiled route's.
            const generic::Problem p{qtype, LinearPolicy::A16Only, n, k, generic::Epilogue::Store};
            const auto tile    = generic::route_tile(ran, generic::Epilogue::Store, tokens);
            const auto traffic = generic::route_traffic(ran, w, p, tokens);
            check(none->workspace_bytes ==
                          generic::executed_workspace_bytes(ran, false, qtype, k, n,
                                                            generic::Epilogue::Store, tokens) &&
                      none->tile.has_value() == tile.has_value() &&
                      (!tile || (none->tile->out_rows == tile->out_rows &&
                                 none->tile->tokens == tile->tokens)) &&
                      none->traffic.has_value() == traffic.has_value(),
                  name + ": the register MMA's workspace, tile and traffic");
            // With room for a chunk the copy runs where the build has it; else still scalar.
            const std::size_t room = std::size_t{1} << 30;
            const auto big         = ask(room);
            check(big.has_value(), name + ": described with workspace");
            if (big) {
                const bool runs = generic::volta_cutlass_call_runs(generic::codec_of(w), n, k,
                                                                   tokens, false, room);
                check((big->resolved.executed == tiled) == runs &&
                          (big->resolved.reason == generic::Demotion::None) == runs,
                      name + ": with room the description follows the shared rule");
                if (runs) {
                    check(big->workspace_bytes ==
                              generic::volta_cutlass_chunk_bytes(n, k, tokens, false, room),
                          name + ": the chunk that fits is the workspace it takes");
                }
            }
            // Around the chunk boundary the figure that gates the launch (run_route passes the
            // aligned free space to the gate, the chunk size and the launch alike) and the
            // description's agree: a smaller free space halves the chunk or refuses it. (The arena
            // itself is not built here: run_route's alignment of a real arena is not reproduced.)
            const std::size_t full = generic::volta_cutlass_chunk_bytes(n, k, tokens, false, room);
            const bool cutlass =
                generic::volta_cutlass_call_runs(generic::codec_of(w), n, k, tokens, false, room);
            // A stub build (no sm_70 kernel) has no chunk: full is 0 and full - 1 would wrap.
            if (full != 0) {
                // A chunk exists only in a build with the sm_70 kernel, and there the class is
                // Volta at this token count: the gate must say yes with 1 GiB free, or the checks
                // at the boundary below would hold vacuously.
                check(cutlass, name + ": with room the CUTLASS call runs");
                for (const std::size_t avail : {full, full - 1, full / 2, std::size_t{1}}) {
                    const auto d    = ask(avail);
                    const bool runs = generic::volta_cutlass_call_runs(generic::codec_of(w), n, k,
                                                                       tokens, false, avail);
                    const std::size_t chunk =
                        generic::volta_cutlass_chunk_bytes(n, k, tokens, false, avail);
                    check(d.has_value() && (d->resolved.executed == tiled) == runs &&
                              (!runs || d->workspace_bytes == chunk) && (!runs || chunk <= avail),
                          name + ": description and gate agree at free " + std::to_string(avail));
                    // At exact fit the whole chunk runs: an off-by-one that refuses exact fit
                    // would halve the chunk and still run.
                    if (avail == full)
                        check(runs && chunk == full && d.has_value() && d->workspace_bytes == full,
                              name + ": the full chunk runs at exact fit");
                    if (avail == full - 1)
                        check(chunk < full, name + ": one byte short halves the chunk or refuses");
                    if (avail == 1) check(!runs, name + ": one byte of workspace cannot run");
                }
            }
        } else {
            check(none->resolved.executed == tiled &&
                      none->resolved.reason == generic::Demotion::None,
                  name + ": a format with a tile keeps its tiled route");
        }
    }
    check(cutlass_only_formats > 0, "at least one CUTLASS-only format was exercised");
    check_issue_1407(payload);
    check(std::string(generic::demotion_name(generic::Demotion::VoltaCopy)) == "volta_copy",
          "demotion name");
    if (failures == 0) std::cout << "route description (volta): ok\n";
    return failures == 0 ? 0 : 1;
}
