// Host side of the block-scaled FP8 prefill tile (generic_fp8_block.h): which calls take it and
// the workspace it reads. A host object of the selector's closure (host_sources.cmake), beside the
// workspace sizing that asks it; the kernels are generic_fp8_block.cu's.

#include "ops/generic/generic_fp8_block.h"

#include "ninferno/ops/prefill_routes.h"
#include "ops/common/native_nvfp4.h"
#include "ops/common/route_probe.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/route_pins.h"

#include <atomic>

namespace ninferno::ops::detail::generic {
namespace {

std::atomic<std::uint64_t> calls{0};

std::size_t aligned256(std::size_t bytes) {
    return (bytes + 255U) & ~static_cast<std::size_t>(255U);
}

} // namespace

std::uint64_t fp8_block_a8_call_count() noexcept { return calls.load(std::memory_order_relaxed); }

void note_fp8_block_a8_call() noexcept { calls.fetch_add(1, std::memory_order_relaxed); }

bool fp8_row_a8_policy(LinearPolicy policy) {
    return kNativeNvfp4 && allows_a4(policy) && current_features().mma_mxf4nvf4;
}

bool fp8_block_a8_admits(QType qtype, LinearPolicy policy, std::int32_t k, std::int32_t tokens) {
    // A pin (--prefill-route) acts in the selector's pinned walk, before the rules: a16 takes the
    // register MMA, a family this format cannot compute keeps the automatic route.
    const bool format =
        fp8_row_scaled(qtype) ? fp8_row_a8_policy(policy) : qtype == QType::FP8_E4M3FN_B128_F32;
    return format && allows_a8(policy) && current_features().mma_fp8 &&
           route_probe_state.quantized_act != 0 && !invariant_routes_active() &&
           prefill_route_tokens(tokens) >= kPrefillBandMinTokens && k > 0 && (k % kFp8BlockK) == 0;
}

std::size_t fp8_block_a8_workspace_bytes(std::int32_t k, std::int32_t tokens) {
    const auto t  = static_cast<std::size_t>(tokens);
    const auto kk = static_cast<std::size_t>(k);
    return aligned256(t * kk) + aligned256(t * (kk / kFp8BlockK) * sizeof(float)) + 256U;
}

bool fp8_block_a8_shape(const GemmArgs& a, Epilogue epilogue) {
    const int row_align = epilogue == Epilogue::SwiGlu ? kFp8BlockRows / 2 : kFp8BlockRows;
    return a.k > 0 && (a.k % kFp8BlockK) == 0 && a.scale_tiles == a.k / kFp8BlockK &&
           a.scales != nullptr && a.codes != nullptr && a.rows > 0 && (a.rows % row_align) == 0 &&
           (a.row_begin % row_align) == 0 &&
           (epilogue != Epilogue::SwiGlu || (a.up_offset % row_align) == 0) && (a.ldx % 4) == 0 &&
           (reinterpret_cast<std::uintptr_t>(a.x) % 8) == 0 && a.tokens > 0;
}

} // namespace ninferno::ops::detail::generic
